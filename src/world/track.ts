import * as THREE from "three";

/** Dimensions of the closed-loop circuit, in metres. */
export const TRACK = {
  roadWidth: 14,
  laneOffset: 3.5, // right-lane offset from the centreline (direction of travel)
} as const;

/**
 * Parking lot attached to the south side of the bottom straight.
 * Slots are perpendicular, nose-in to the south kerb, served by the aisle
 * between the track and the slot row.
 */
export const PARKING_LOT = {
  centerX: -9,
  centerZ: 69,
  width: 42, // along X
  depth: 16, // along Z (aisle + one row of slots)
  slotWidth: 2.9,
  slotDepth: 6,
  slotCount: 14,
  surfaceY: 0.095, // top face of the apron slab
} as const;

/** World centre of parking slot `index` (0-based), sitting on the apron. */
export function getParkingSlotCenter(index: number): THREE.Vector3 {
  const totalSlotWidth = PARKING_LOT.slotCount * PARKING_LOT.slotWidth;
  const x = PARKING_LOT.centerX - totalSlotWidth / 2 + (index + 0.5) * PARKING_LOT.slotWidth;
  const z = PARKING_LOT.centerZ + PARKING_LOT.depth / 2 - PARKING_LOT.slotDepth / 2 - 0.4;
  return new THREE.Vector3(x, PARKING_LOT.surfaceY, z);
}

/** Guardrail walls along both edges of the circuit (visual + physics). */
export const BARRIER = {
  offset: TRACK.roadWidth / 2 + 1.3, // from the centreline, each side
  height: 1.15, // above the autopilot sensor ray height (1.0 m) so walls are seen
  thickness: 0.4,
  sampleStep: 4, // metres along the loop per wall segment
} as const;

/**
 * The outer (south) barrier has a gap in front of the parking lot on the
 * bottom straight — that opening is the parking entrance/exit. `lateral`
 * is the signed offset side (+1 inner/right, -1 outer/left of travel).
 */
export function isParkingGap(pos: { x: number; z: number }, lateral: number): boolean {
  if (lateral >= 0 || pos.z <= 38) return false;
  const west = PARKING_LOT.centerX - PARKING_LOT.width / 2 - 1;
  const east = PARKING_LOT.centerX + PARKING_LOT.width / 2 + 1;
  return pos.x >= west && pos.x <= east;
}

const ROAD_TEXTURE_TILE_LENGTH = 10;

export interface PathFrame {
  position: THREE.Vector3;
  tangent: THREE.Vector3;
  /** Vector to the right of the direction of travel. */
  right: THREE.Vector3;
  /** Yaw so that local +Z maps onto the tangent (car forward = +Z). */
  yaw: number;
}

export interface TrackPath {
  /** Dense centreline points, ~1 m apart, y = 0. */
  points: THREE.Vector3[];
  tangents: THREE.Vector3[];
  rights: THREE.Vector3[];
  /** cumulative[i] = distance from points[0] to points[i] along the loop. */
  cumulative: number[];
  /** Total loop length, including the closing segment. */
  length: number;
}

export interface TrackData {
  group: THREE.Group;
  path: TrackPath;
  /** Right-lane waypoints, every 5 m — this is what the autopilot will follow. */
  waypoints: THREE.Vector3[];
  /** Start pose on the right lane. */
  start: PathFrame;
  checkpoints: THREE.Vector3[];
  length: number;
}

// ---------------------------------------------------------------------------
// Centreline: a varied street circuit (straights, sweepers, a hairpin, an
// S-chicane and a pinch on the east side), travelled clockwise seen from
// above. A closed centripetal Catmull-Rom spline through the control points
// below gives smooth corners without overshoot.
// ---------------------------------------------------------------------------

/** Control points (x, z) of the circuit centreline, in driving order. */
const CENTRELINE_CONTROL_POINTS: ReadonlyArray<readonly [number, number]> = [
  [34, 50], // bottom straight, start/finish nearby (heading -X)
  [8, 52],
  [-26, 52],
  [-52, 40], // turn-in on the west side
  [-64, 16], // west sweeper
  [-60, -10], // west hairpin entry
  [-42, -26], // S-chicane, apex in
  [-36, -48], // S-chicane, apex out
  [-12, -58], // onto the top straight
  [22, -56],
  [50, -46], // top-right bend (heading +X, then turning south)
  [58, -28], // east sweeper bulging out
  [52, -4], // pinch back in
  [61, 16], // east hairpin bulging out
  [54, 34],
  [42, 44], // easing back onto the bottom straight
];

function createCentrelinePoints(): THREE.Vector3[] {
  const controlPoints = CENTRELINE_CONTROL_POINTS.map(([x, z]) => new THREE.Vector3(x, 0, z));
  const curve = new THREE.CatmullRomCurve3(controlPoints, true, "centripetal");
  // ~1 m spacing along the loop; the last point duplicates the first.
  const spaced = curve.getSpacedPoints(720);
  spaced.pop();
  return spaced.map((p) => new THREE.Vector3(p.x, 0, p.z));
}

export function createTrackPath(): TrackPath {
  const points = createCentrelinePoints();
  const n = points.length;
  const tangents: THREE.Vector3[] = [];
  const rights: THREE.Vector3[] = [];
  const cumulative: number[] = new Array(n).fill(0);

  for (let i = 0; i < n; i++) {
    const prev = points[(i - 1 + n) % n];
    const next = points[(i + 1) % n];
    const tangent = next.clone().sub(prev).setY(0).normalize();
    tangents.push(tangent);
    rights.push(new THREE.Vector3(-tangent.z, 0, tangent.x));
    if (i > 0) cumulative[i] = cumulative[i - 1] + points[i].distanceTo(points[i - 1]);
  }

  const length = cumulative[n - 1] + points[n - 1].distanceTo(points[0]);
  return { points, tangents, rights, cumulative, length };
}

/** Frame (position/tangent/right) at an arc-length distance, with lateral offset. */
export function getPathFrame(path: TrackPath, distance: number, lateralOffset = 0): PathFrame {
  const { points, cumulative, length } = path;
  const n = points.length;
  const d = ((distance % length) + length) % length;

  let i = 0;
  while (i < n - 1 && cumulative[i + 1] <= d) i++;

  const a = points[i];
  const b = points[(i + 1) % n];
  const segStart = cumulative[i];
  const segEnd = i + 1 < n ? cumulative[i + 1] : length;
  const segLen = Math.max(segEnd - segStart, 1e-6);
  const t = THREE.MathUtils.clamp((d - segStart) / segLen, 0, 1);

  const position = a.clone().lerp(b, t);
  const tangent = b.clone().sub(a).setY(0).normalize();
  const right = new THREE.Vector3(-tangent.z, 0, tangent.x);
  position.addScaledVector(right, lateralOffset);

  return { position, tangent, right, yaw: Math.atan2(tangent.x, tangent.z) };
}

export function resamplePath(path: TrackPath, step: number, lateralOffset = 0): THREE.Vector3[] {
  const out: THREE.Vector3[] = [];
  for (let d = 0; d < path.length; d += step) {
    out.push(getPathFrame(path, d, lateralOffset).position);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Procedural textures
// ---------------------------------------------------------------------------

function seededRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function createRoadTexture(): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;

  ctx.fillStyle = "#353a42";
  ctx.fillRect(0, 0, size, size);

  // Asphalt noise
  const rand = seededRand(1234);
  for (let i = 0; i < 5200; i++) {
    const shade = rand() > 0.5 ? "255,255,255" : "0,0,0";
    ctx.fillStyle = `rgba(${shade},${(rand() * 0.09).toFixed(3)})`;
    ctx.fillRect(rand() * size, rand() * size, 1.6, 1.6);
  }

  // Darker tyre bands
  ctx.fillStyle = "rgba(0,0,0,0.13)";
  ctx.fillRect(84, 0, 72, size);
  ctx.fillRect(356, 0, 72, size);

  // Solid edge lines
  ctx.fillStyle = "#e9edf2";
  ctx.fillRect(16, 0, 10, size);
  ctx.fillRect(size - 26, 0, 10, size);

  // Lane dashes (quarter lines)
  ctx.fillStyle = "rgba(233,237,242,0.8)";
  for (let y = 0; y < size; y += 128) {
    ctx.fillRect(122, y, 8, 62);
    ctx.fillRect(size - 130, y, 8, 62);
  }

  // Centre dash — one dash per tile
  ctx.fillStyle = "#f5c542";
  ctx.fillRect(size / 2 - 10, 30, 20, 250);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapT = THREE.RepeatWrapping;
  texture.anisotropy = 8;
  return texture;
}

function createCheckerTexture(): THREE.CanvasTexture {
  const cols = 8;
  const rows = 4;
  const cell = 32;
  const canvas = document.createElement("canvas");
  canvas.width = cols * cell;
  canvas.height = rows * cell;
  const ctx = canvas.getContext("2d")!;
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      ctx.fillStyle = (x + y) % 2 === 0 ? "#f8fafc" : "#111827";
      ctx.fillRect(x * cell, y * cell, cell, cell);
    }
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function createBannerTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 1024;
  canvas.height = 128;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#ea580c";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#ffffff";
  ctx.font = "700 78px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("S T A R T", canvas.width / 2, canvas.height / 2 + 4);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

/** Ribbon strip following the centreline. UV.v runs along the loop length. */
function ribbonGeometry(path: TrackPath, width: number, y: number): THREE.BufferGeometry {
  const { points, rights, cumulative, length } = path;
  const n = points.length;
  const half = width / 2;
  // Whole number of texture tiles around the loop so the seam at s=0 is invisible.
  const tile = length / Math.round(length / ROAD_TEXTURE_TILE_LENGTH);

  const positions = new Float32Array(n * 2 * 3);
  const uvs = new Float32Array(n * 2 * 2);

  for (let i = 0; i < n; i++) {
    const p = points[i];
    const r = rights[i];
    const lx = p.x - r.x * half;
    const lz = p.z - r.z * half;
    const rx = p.x + r.x * half;
    const rz = p.z + r.z * half;

    positions.set([lx, y, lz, rx, y, rz], i * 6);
    const v = cumulative[i] / tile;
    uvs.set([0, v, 1, v], i * 4);
  }

  const indices: number[] = [];
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const l0 = i * 2;
    const r0 = i * 2 + 1;
    const l1 = j * 2;
    const r1 = j * 2 + 1;
    indices.push(l0, r0, l1, r0, r1, l1);
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

/**
 * Grass infield: the centreline offset inwards (right side of travel) by half
 * the road width, so it tucks under the asphalt edge. Shape points use
 * (x, -z) because the shape is rotated -90° about X to lie in the XZ plane;
 * the reversed order keeps the face normal pointing up.
 */
function infieldGeometry(path: TrackPath): THREE.BufferGeometry {
  const offset = TRACK.roadWidth / 2 + 0.5;
  const samples: THREE.Vector2[] = [];
  for (let i = 0; i < path.points.length; i += 4) {
    const p = path.points[i];
    const r = path.rights[i];
    samples.push(new THREE.Vector2(p.x + r.x * offset, -(p.z + r.z * offset)));
  }
  samples.reverse();

  const shape = new THREE.Shape();
  shape.moveTo(samples[0].x, samples[0].y);
  for (let i = 1; i < samples.length; i++) shape.lineTo(samples[i].x, samples[i].y);
  shape.closePath();

  const geometry = new THREE.ShapeGeometry(shape);
  geometry.rotateX(-Math.PI / 2);
  return geometry;
}

// ---------------------------------------------------------------------------
// Track assembly
// ---------------------------------------------------------------------------

function addStartLine(group: THREE.Group, frame: PathFrame) {
  const gate = new THREE.Group();
  gate.position.copy(frame.position);
  gate.rotation.y = frame.yaw;

  const checkerGeo = new THREE.PlaneGeometry(TRACK.roadWidth, 3.2);
  checkerGeo.rotateX(-Math.PI / 2);
  const checker = new THREE.Mesh(
    checkerGeo,
    new THREE.MeshStandardMaterial({ map: createCheckerTexture(), roughness: 0.9 }),
  );
  checker.position.y = 0.055;
  checker.receiveShadow = true;
  gate.add(checker);

  // Arch pillars + beam
  const pillarMat = new THREE.MeshStandardMaterial({ color: 0x9aa3ad, roughness: 0.7 });
  const half = TRACK.roadWidth / 2;
  const pillarGeo = new THREE.BoxGeometry(0.9, 6.8, 0.9);
  for (const side of [-1, 1]) {
    const pillar = new THREE.Mesh(pillarGeo, pillarMat);
    pillar.position.set(side * (half + 1.1), 3.4, 0);
    pillar.castShadow = true;
    gate.add(pillar);
  }

  const beam = new THREE.Mesh(
    new THREE.BoxGeometry(TRACK.roadWidth + 3.2, 1.15, 0.7),
    new THREE.MeshStandardMaterial({ color: 0x374151, roughness: 0.8 }),
  );
  beam.position.y = 6.55;
  beam.castShadow = true;
  gate.add(beam);

  const bannerMat = new THREE.MeshStandardMaterial({ map: createBannerTexture(), roughness: 0.85 });
  const bannerGeo = new THREE.PlaneGeometry(TRACK.roadWidth + 2.6, 1.05);
  const bannerFront = new THREE.Mesh(bannerGeo, bannerMat);
  bannerFront.position.set(0, 6.55, 0.37);
  gate.add(bannerFront);
  const bannerBack = new THREE.Mesh(bannerGeo, bannerMat);
  bannerBack.position.set(0, 6.55, -0.37);
  bannerBack.rotation.y = Math.PI;
  gate.add(bannerBack);

  group.add(gate);
}

function addCheckpointGate(group: THREE.Group, frame: PathFrame) {
  const gate = new THREE.Group();
  gate.position.copy(frame.position);
  gate.rotation.y = frame.yaw;

  const sheet = new THREE.Mesh(
    new THREE.PlaneGeometry(TRACK.roadWidth, 4.4),
    new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.15,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  sheet.position.y = 2.6;
  gate.add(sheet);

  const poleMat = new THREE.MeshStandardMaterial({
    color: 0x164e63,
    emissive: 0x22d3ee,
    emissiveIntensity: 0.7,
    roughness: 0.5,
  });
  const poleGeo = new THREE.CylinderGeometry(0.13, 0.13, 4.9, 8);
  const half = TRACK.roadWidth / 2;
  for (const side of [-1, 1]) {
    const pole = new THREE.Mesh(poleGeo, poleMat);
    pole.position.set(side * (half - 0.2), 2.45, 0);
    gate.add(pole);
  }

  group.add(gate);
}

function createNoiseTexture(baseColor: string): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = baseColor;
  ctx.fillRect(0, 0, size, size);
  const rand = seededRand(555);
  for (let i = 0; i < 2600; i++) {
    const shade = rand() > 0.5 ? "255,255,255" : "0,0,0";
    ctx.fillStyle = `rgba(${shade},${(rand() * 0.09).toFixed(3)})`;
    ctx.fillRect(rand() * size, rand() * size, 1.6, 1.6);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(8, 3);
  texture.anisotropy = 8;
  return texture;
}

function createArrowTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 128;
  const ctx = canvas.getContext("2d")!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "rgba(248,250,252,0.92)";
  ctx.fillRect(18, 52, 142, 24);
  ctx.beginPath();
  ctx.moveTo(160, 26);
  ctx.lineTo(160, 102);
  ctx.lineTo(238, 64);
  ctx.closePath();
  ctx.fill();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function createParkingSignTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#2563eb";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#ffffff";
  ctx.font = "700 190px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("P", canvas.width / 2, canvas.height / 2 + 12);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

/** Parking apron with slot markings, wheel stops, direction arrows and a P sign. */
function addParkingLot(group: THREE.Group) {
  const lot = new THREE.Group();
  lot.name = "parking-lot";
  const { centerX, centerZ, width, depth, slotWidth, slotDepth, slotCount, surfaceY } = PARKING_LOT;
  const southEdgeZ = centerZ + depth / 2;

  // Asphalt apron slab
  const apron = new THREE.Mesh(
    new THREE.BoxGeometry(width, 0.09, depth),
    new THREE.MeshStandardMaterial({ map: createNoiseTexture("#3a3f47"), roughness: 0.95 }),
  );
  apron.position.set(centerX, surfaceY - 0.045, centerZ);
  apron.receiveShadow = true;
  lot.add(apron);

  const lineMat = new THREE.MeshStandardMaterial({ color: 0xe9edf2, roughness: 0.9 });
  const lineGeo = new THREE.BoxGeometry(0.14, 0.03, slotDepth);
  const stopGeo = new THREE.BoxGeometry(1.6, 0.18, 0.28);
  const stopMat = new THREE.MeshStandardMaterial({ color: 0x9aa3ad, roughness: 0.95 });

  const slotZ = centerZ + depth / 2 - slotDepth / 2 - 0.4; // slot row centreline
  const firstBoundaryX = centerX - (slotCount * slotWidth) / 2;

  // Slot divider lines, back line and wheel stops
  for (let i = 0; i <= slotCount; i++) {
    const line = new THREE.Mesh(lineGeo, lineMat);
    line.position.set(firstBoundaryX + i * slotWidth, surfaceY + 0.016, slotZ);
    lot.add(line);
  }
  const backLine = new THREE.Mesh(new THREE.BoxGeometry(slotCount * slotWidth, 0.03, 0.14), lineMat);
  backLine.position.set(centerX, surfaceY + 0.016, slotZ + slotDepth / 2);
  lot.add(backLine);

  for (let i = 0; i < slotCount; i++) {
    const stop = new THREE.Mesh(stopGeo, stopMat);
    stop.position.set(firstBoundaryX + (i + 0.5) * slotWidth, surfaceY + 0.09, southEdgeZ - 0.75);
    stop.castShadow = true;
    lot.add(stop);
  }

  // South kerb
  const kerb = new THREE.Mesh(
    new THREE.BoxGeometry(width, 0.22, 0.45),
    new THREE.MeshStandardMaterial({ color: 0xb6bcc2, roughness: 0.95 }),
  );
  kerb.position.set(centerX, 0.11, southEdgeZ + 0.22);
  kerb.castShadow = true;
  lot.add(kerb);

  // Direction arrows in the aisle, pointing west (into the lot from the east end).
  // The canvas arrow points +X; rotating the mesh by PI flips it to -X.
  const arrowMat = new THREE.MeshBasicMaterial({
    map: createArrowTexture(),
    transparent: true,
    depthWrite: false,
  });
  const arrowGeo = new THREE.PlaneGeometry(4.4, 2.2);
  arrowGeo.rotateX(-Math.PI / 2);
  for (const x of [-22, -2]) {
    const arrow = new THREE.Mesh(arrowGeo, arrowMat);
    arrow.position.set(x, surfaceY + 0.02, centerZ - depth / 2 + 4.2);
    arrow.rotation.y = Math.PI;
    lot.add(arrow);
  }

  // Parking signs at both frontage corners (entrance east, exit west),
  // visible from the road through the barrier gap.
  const signPoleGeo = new THREE.CylinderGeometry(0.07, 0.07, 3.4, 8);
  const signPoleMat = new THREE.MeshStandardMaterial({ color: 0x6b7280, roughness: 0.6, metalness: 0.4 });
  const signMat = new THREE.MeshStandardMaterial({ map: createParkingSignTexture(), roughness: 0.7 });
  const signGeo = new THREE.PlaneGeometry(1.35, 1.35);
  const makePSign = (x: number, z: number) => {
    const signGroup = new THREE.Group();
    signGroup.position.set(x, 0, z);
    const pole = new THREE.Mesh(signPoleGeo, signPoleMat);
    pole.position.y = 1.7;
    pole.castShadow = true;
    signGroup.add(pole);
    const signFront = new THREE.Mesh(signGeo, signMat);
    signFront.position.set(0, 3.3, -0.05);
    signFront.rotation.y = Math.PI; // faces the track (north, -Z)
    signGroup.add(signFront);
    const signBack = new THREE.Mesh(signGeo, signMat);
    signBack.position.set(0, 3.3, 0.05);
    signGroup.add(signBack);
    lot.add(signGroup);
  };
  makePSign(centerX + width / 2 + 1.2, centerZ - depth / 2 + 1.2);
  makePSign(centerX - width / 2 - 1.2, centerZ - depth / 2 + 1.2);

  group.add(lot);
}

function createBarrierTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#e8e8ea";
  ctx.fillRect(0, 0, 128, 64);
  ctx.fillStyle = "#d93030";
  ctx.fillRect(128, 0, 128, 64);
  ctx.fillStyle = "rgba(0,0,0,0.18)";
  ctx.fillRect(0, 0, 256, 8);
  const rand = seededRand(99);
  for (let i = 0; i < 500; i++) {
    ctx.fillStyle = `rgba(0,0,0,${(rand() * 0.08).toFixed(3)})`;
    ctx.fillRect(rand() * 256, rand() * 64, 1.6, 1.6);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.anisotropy = 8;
  return texture;
}

/** One guardrail wall following the centreline at a lateral offset. */
function buildBarrierWall(path: TrackPath, side: number, material: THREE.Material): THREE.Mesh {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  let vtx = 0;

  const frames: Array<{ pos: THREE.Vector3; d: number }> = [];
  for (let d = 0; d < path.length; d += BARRIER.sampleStep) {
    frames.push({ pos: getPathFrame(path, d, side * BARRIER.offset).position, d });
  }

  for (let i = 0; i < frames.length; i++) {
    const a = frames[i];
    const b = frames[(i + 1) % frames.length];
    const mid = { x: (a.pos.x + b.pos.x) / 2, z: (a.pos.z + b.pos.z) / 2 };
    if (isParkingGap(mid, side)) continue;
    const dNext = i + 1 < frames.length ? b.d : path.length;
    positions.push(
      a.pos.x, 0.02, a.pos.z,
      b.pos.x, 0.02, b.pos.z,
      a.pos.x, BARRIER.height, a.pos.z,
      b.pos.x, BARRIER.height, b.pos.z,
    );
    uvs.push(a.d / 4, 0, dNext / 4, 0, a.d / 4, 1, dNext / 4, 1);
    indices.push(vtx, vtx + 1, vtx + 2, vtx + 1, vtx + 3, vtx + 2);
    vtx += 4;
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();

  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function buildBarriers(path: TrackPath): THREE.Group {
  const group = new THREE.Group();
  group.name = "barriers";
  const material = new THREE.MeshStandardMaterial({
    map: createBarrierTexture(),
    roughness: 0.9,
    side: THREE.DoubleSide,
  });
  group.add(buildBarrierWall(path, 1, material));
  group.add(buildBarrierWall(path, -1, material));
  return group;
}

/**
 * Canvas arrow for the road entrance marking. Canvas x = east, canvas y
 * (down) = south when mapped onto a flat plane, so this draws a westbound
 * left-turn arrow: enter from the right, bend down into the lot.
 */
function createEntranceArrowTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d")!;
  ctx.clearRect(0, 0, 256, 256);
  ctx.strokeStyle = "rgba(248,250,252,0.95)";
  ctx.lineWidth = 26;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(238, 66);
  ctx.lineTo(112, 66);
  ctx.quadraticCurveTo(52, 66, 52, 132);
  ctx.lineTo(52, 208);
  ctx.stroke();
  ctx.fillStyle = "rgba(248,250,252,0.95)";
  ctx.beginPath();
  ctx.moveTo(52, 244);
  ctx.lineTo(24, 200);
  ctx.lineTo(80, 200);
  ctx.closePath();
  ctx.fill();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

/** Canvas arrow pointing north-west (up-left), for the lot exit marking. */
function createExitArrowTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d")!;
  ctx.clearRect(0, 0, 256, 256);
  ctx.strokeStyle = "rgba(248,250,252,0.95)";
  ctx.lineWidth = 26;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(196, 208);
  ctx.lineTo(84, 96);
  ctx.stroke();
  ctx.fillStyle = "rgba(248,250,252,0.95)";
  ctx.beginPath();
  ctx.moveTo(56, 56);
  ctx.lineTo(112, 62);
  ctx.lineTo(62, 112);
  ctx.closePath();
  ctx.fill();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

/**
 * Make the parking entrance/exit obvious from the road: yellow corner
 * blocks at the barrier opening, a painted left-turn arrow on the road
 * east of the lot, and a painted exit arrow in the aisle at the west end.
 */
function addParkingEntranceMarkings(group: THREE.Group) {
  const markings = new THREE.Group();
  markings.name = "parking-entrance-markings";

  const blockMat = new THREE.MeshStandardMaterial({ color: 0xfacc15, roughness: 0.8 });
  const blockGeo = new THREE.BoxGeometry(1.4, BARRIER.height, 0.5);
  for (const x of [PARKING_LOT.centerX - PARKING_LOT.width / 2 - 1.2, PARKING_LOT.centerX + PARKING_LOT.width / 2 + 1.2]) {
    const block = new THREE.Mesh(blockGeo, blockMat);
    block.position.set(x, BARRIER.height / 2, 60.3);
    block.castShadow = true;
    markings.add(block);
  }

  const entranceGeo = new THREE.PlaneGeometry(8, 8);
  entranceGeo.rotateX(-Math.PI / 2);
  const entranceArrow = new THREE.Mesh(
    entranceGeo,
    new THREE.MeshBasicMaterial({ map: createEntranceArrowTexture(), transparent: true, depthWrite: false }),
  );
  entranceArrow.position.set(17, 0.08, 54.5);
  markings.add(entranceArrow);

  const exitGeo = new THREE.PlaneGeometry(7, 7);
  exitGeo.rotateX(-Math.PI / 2);
  const exitArrow = new THREE.Mesh(
    exitGeo,
    new THREE.MeshBasicMaterial({ map: createExitArrowTexture(), transparent: true, depthWrite: false }),
  );
  exitArrow.position.set(-25, PARKING_LOT.surfaceY + 0.035, 64.5);
  markings.add(exitArrow);

  group.add(markings);
}

export function buildTrack(): TrackData {
  const path = createTrackPath();
  const group = new THREE.Group();
  group.name = "track";

  // Grass base
  const groundGeo = new THREE.PlaneGeometry(360, 270);
  groundGeo.rotateX(-Math.PI / 2);
  const ground = new THREE.Mesh(
    groundGeo,
    new THREE.MeshStandardMaterial({ color: 0x6cae5f, roughness: 1 }),
  );
  ground.receiveShadow = true;
  group.add(ground);

  // Infield (slightly different green, following the circuit shape)
  const infield = new THREE.Mesh(
    infieldGeometry(path),
    new THREE.MeshStandardMaterial({ color: 0x74b767, roughness: 1 }),
  );
  infield.position.y = 0.012;
  infield.receiveShadow = true;
  group.add(infield);

  // Sidewalk ribbon under the asphalt
  const sidewalk = new THREE.Mesh(
    ribbonGeometry(path, TRACK.roadWidth + 4.6, 0.02),
    new THREE.MeshStandardMaterial({ color: 0xc3c8cd, roughness: 0.95 }),
  );
  sidewalk.receiveShadow = true;
  group.add(sidewalk);

  // Asphalt with painted markings
  const asphalt = new THREE.Mesh(
    ribbonGeometry(path, TRACK.roadWidth, 0.035),
    new THREE.MeshStandardMaterial({ map: createRoadTexture(), roughness: 0.95 }),
  );
  asphalt.receiveShadow = true;
  group.add(asphalt);

  // Parking lot south of the bottom straight
  addParkingLot(group);

  // Guardrail walls both sides (with the parking entrance gap), plus
  // painted entrance/exit markings at the lot frontage.
  group.add(buildBarriers(path));
  addParkingEntranceMarkings(group);

  // Start/finish on the bottom straight, near x = 18, z = 52
  let startIndex = 0;
  let startBest = Infinity;
  for (let i = 0; i < path.points.length; i++) {
    const dSq = (path.points[i].x - 18) ** 2 + (path.points[i].z - 52) ** 2;
    if (dSq < startBest) {
      startBest = dSq;
      startIndex = i;
    }
  }
  const startDistance = path.cumulative[startIndex];
  const startCentreFrame = getPathFrame(path, startDistance, 0);
  addStartLine(group, startCentreFrame);
  const start = getPathFrame(path, startDistance, TRACK.laneOffset);

  // Checkpoints at 25 / 50 / 75 % of the loop
  const checkpoints: THREE.Vector3[] = [];
  for (const fraction of [0.25, 0.5, 0.75]) {
    const frame = getPathFrame(path, path.length * fraction, 0);
    addCheckpointGate(group, frame);
    checkpoints.push(frame.position.clone());
  }

  // Right-lane waypoints for the autopilot (next stage)
  const waypoints = resamplePath(path, 5, TRACK.laneOffset);

  return { group, path, waypoints, start, checkpoints, length: path.length };
}
