import * as THREE from "three";
import {
  PARKING_LOT,
  TRACK,
  getParkingSlotCenter,
  getPathFrame,
  type TrackData,
} from "./track";
import { buildCar } from "../vehicles/car";
import type { BoxColliderSpec } from "../physics/colliders";

/** Deterministic pseudo-random generator so the city layout is stable. */
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Approximate distance from a point to the track centreline. */
function distanceToPath(track: TrackData, position: THREE.Vector3): number {
  let bestSq = Infinity;
  const { points } = track.path;
  for (let i = 0; i < points.length; i += 6) {
    const dSq = (points[i].x - position.x) ** 2 + (points[i].z - position.z) ** 2;
    if (dSq < bestSq) bestSq = dSq;
  }
  return Math.sqrt(bestSq);
}

/** True if the point falls inside the parking lot (with margin). */
function isInsideParking(position: THREE.Vector3, margin = 3): boolean {
  const halfW = PARKING_LOT.width / 2 + margin;
  const halfD = PARKING_LOT.depth / 2 + margin;
  return (
    Math.abs(position.x - PARKING_LOT.centerX) < halfW &&
    Math.abs(position.z - PARKING_LOT.centerZ) < halfD
  );
}

function createBuildingTexture(): THREE.CanvasTexture {
  const w = 256;
  const h = 512;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const rand = mulberry32(777);

  ctx.fillStyle = "#ddd6c9";
  ctx.fillRect(0, 0, w, h);

  const cols = 6;
  const rows = 12;
  const padX = 14;
  const padY = 16;
  const cellW = (w - padX * 2) / cols;
  const cellH = (h - padY * 2) / rows;
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const lit = rand() > 0.72;
      ctx.fillStyle = lit ? "#ffd98a" : rand() > 0.5 ? "#31404f" : "#3d4f61";
      ctx.fillRect(padX + x * cellW + 5, padY + y * cellH + 7, cellW - 10, cellH - 14);
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

function buildBuildings(track: TrackData): { group: THREE.Group; colliders: BoxColliderSpec[] } {
  const group = new THREE.Group();
  group.name = "buildings";
  const colliders: BoxColliderSpec[] = [];
  const rand = mulberry32(20240);
  const { path } = track;

  const facade = createBuildingTexture();
  const tints = [0xffffff, 0xe3d3bd, 0xc9d4e2, 0xdcc8c8, 0xcfe0d2];
  const sideMaterials = tints.map(
    (color) => new THREE.MeshStandardMaterial({ map: facade, color, roughness: 0.9 }),
  );
  const roofMaterial = new THREE.MeshStandardMaterial({ color: 0x4b5563, roughness: 1 });

  // Shared unit box (base at y=0) so each building is just a scaled mesh.
  const unitBox = new THREE.BoxGeometry(1, 1, 1);
  unitBox.translate(0, 0.5, 0);

  const addBuilding = (distance: number, lateral: number, minH: number, maxH: number) => {
    const frame = getPathFrame(path, distance, lateral);
    // Keep buildings out of the parking lot and clear of other parts of the
    // circuit (the chicane/pinch bring distant sections close together).
    if (isInsideParking(frame.position)) return;

    const widthAlongRoad = 10 + rand() * 7; // tangent axis  (local +Z after yaw)
    const depthRadial = 10 + rand() * 7; //   radial axis   (local +X after yaw)
    const clearance = TRACK.roadWidth / 2 + Math.max(depthRadial, widthAlongRoad) / 2 + 1.2;
    if (distanceToPath(track, frame.position) < clearance) return;

    const height = minH + rand() * (maxH - minH);
    const side = sideMaterials[Math.floor(rand() * sideMaterials.length)];

    const mesh = new THREE.Mesh(unitBox, [side, side, roofMaterial, roofMaterial, side, side]);
    mesh.position.copy(frame.position);
    mesh.rotation.y = frame.yaw;
    mesh.scale.set(depthRadial, height, widthAlongRoad);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);
    colliders.push({
      x: frame.position.x,
      z: frame.position.z,
      yaw: frame.yaw,
      halfX: depthRadial / 2,
      halfY: height / 2,
      halfZ: widthAlongRoad / 2,
      centerY: height / 2,
    });
  };

  // First row just outside the track, following the loop.
  for (let d = 6; d < path.length; d += 17 + rand() * 5) {
    addBuilding(d, -(TRACK.roadWidth / 2 + 11 + rand() * 6), 9, 26);
  }
  // Taller second row behind it for skyline depth.
  for (let d = 16; d < path.length; d += 26 + rand() * 7) {
    addBuilding(d, -(TRACK.roadWidth / 2 + 27 + rand() * 9), 16, 38);
  }

  return { group, colliders };
}

function buildTrees(track: TrackData): THREE.Group {
  const group = new THREE.Group();
  group.name = "trees";
  const rand = mulberry32(9911);
  const { path } = track;

  const trunkGeo = new THREE.CylinderGeometry(0.16, 0.3, 1.7, 6);
  trunkGeo.translate(0, 0.85, 0);
  const broadGeo = new THREE.IcosahedronGeometry(1.55, 0);
  broadGeo.translate(0, 2.9, 0);
  const pineGeo = new THREE.ConeGeometry(1.35, 3.6, 7);
  pineGeo.translate(0, 3.1, 0);

  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x7a5230, roughness: 1 });
  const leafMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 1, flatShading: true });

  const broadleaf: THREE.Matrix4[] = [];
  const pines: THREE.Matrix4[] = [];
  const colours: THREE.Color[] = [];
  const dummy = new THREE.Object3D();

  // Rings just inside and outside the road, alternating.
  let stepIndex = 0;
  for (let d = 4; d < path.length; d += 13 + rand() * 5) {
    const inward = stepIndex % 2 === 0;
    const lateral = (inward ? 1 : -1) * (TRACK.roadWidth / 2 + 4.6 + rand() * 2.5);
    const frame = getPathFrame(path, d, lateral);

    // Skip trees in the parking lot or squeezed between close track sections.
    if (isInsideParking(frame.position, 2)) {
      stepIndex++;
      continue;
    }
    if (distanceToPath(track, frame.position) < TRACK.roadWidth / 2 + 2.2) {
      stepIndex++;
      continue;
    }

    const s = 0.85 + rand() * 0.5;
    dummy.position.copy(frame.position);
    dummy.rotation.set(0, rand() * Math.PI * 2, 0);
    dummy.scale.setScalar(s);
    dummy.updateMatrix();

    if (rand() > 0.45) {
      broadleaf.push(dummy.matrix.clone());
      colours.push(new THREE.Color().setHSL(0.29 + rand() * 0.05, 0.5, 0.32 + rand() * 0.14));
    } else {
      pines.push(dummy.matrix.clone());
    }
    stepIndex++;
  }

  const broadMesh = new THREE.InstancedMesh(broadGeo, leafMat, broadleaf.length);
  broadleaf.forEach((m, i) => {
    broadMesh.setMatrixAt(i, m);
    broadMesh.setColorAt(i, colours[i]);
  });
  broadMesh.castShadow = true;
  if (broadMesh.instanceColor) broadMesh.instanceColor.needsUpdate = true;
  group.add(broadMesh);

  const pineMat = new THREE.MeshStandardMaterial({ color: 0x2f6b3a, roughness: 1, flatShading: true });
  const pineMesh = new THREE.InstancedMesh(pineGeo, pineMat, pines.length);
  pines.forEach((m, i) => pineMesh.setMatrixAt(i, m));
  pineMesh.castShadow = true;
  group.add(pineMesh);

  // Shared trunks for both types (positions/scales are identical draws).
  const trunkCount = broadleaf.length + pines.length;
  const trunkMesh = new THREE.InstancedMesh(trunkGeo, trunkMat, trunkCount);
  [...broadleaf, ...pines].forEach((m, i) => trunkMesh.setMatrixAt(i, m));
  trunkMesh.castShadow = true;
  group.add(trunkMesh);

  return group;
}

function buildLamps(track: TrackData): THREE.Group {
  const group = new THREE.Group();
  group.name = "lamps";
  const { path } = track;

  const poleMat = new THREE.MeshStandardMaterial({ color: 0x6b7280, roughness: 0.6, metalness: 0.4 });
  const headMat = new THREE.MeshStandardMaterial({
    color: 0xfff3c4,
    emissive: 0xffdf8a,
    emissiveIntensity: 0.9,
    roughness: 0.4,
  });
  const poleGeo = new THREE.CylinderGeometry(0.09, 0.13, 5, 7);
  const armGeo = new THREE.BoxGeometry(2.4, 0.16, 0.16);
  const headGeo = new THREE.SphereGeometry(0.32, 10, 8);

  for (let d = 10; d < path.length; d += 36) {
    const frame = getPathFrame(path, d, -(TRACK.roadWidth / 2 + 1.6));
    // Skip lamps that would land on another part of the track at the
    // chicane/pinch where sections pass close to each other.
    if (distanceToPath(track, frame.position) < TRACK.roadWidth / 2 + 1.0) continue;

    const lamp = new THREE.Group();
    lamp.position.copy(frame.position);
    lamp.rotation.y = frame.yaw; // local +X points away from the road (left/outward)

    const pole = new THREE.Mesh(poleGeo, poleMat);
    pole.position.y = 2.5;
    pole.castShadow = true;
    lamp.add(pole);

    const arm = new THREE.Mesh(armGeo, poleMat);
    arm.position.set(-1.1, 4.9, 0); // arm reaches back over the road
    lamp.add(arm);

    const head = new THREE.Mesh(headGeo, headMat);
    head.position.set(-2.25, 4.78, 0);
    lamp.add(head);

    group.add(lamp);
  }

  return group;
}

/** A few cars parked nose-in (one backed-in) in the marked slots. */
function buildParkedCars(): { group: THREE.Group; colliders: BoxColliderSpec[] } {
  const group = new THREE.Group();
  group.name = "parked-cars";
  const colliders: BoxColliderSpec[] = [];

  const parked: Array<{ slot: number; color: number; backedIn: boolean }> = [
    { slot: 1, color: 0xdc2626, backedIn: false },
    { slot: 3, color: 0xe5e7eb, backedIn: true },
    { slot: 6, color: 0x059669, backedIn: false },
    { slot: 9, color: 0xf59e0b, backedIn: false },
    { slot: 12, color: 0x334155, backedIn: true },
  ];

  for (const { slot, color, backedIn } of parked) {
    const car = buildCar(color);
    const center = getParkingSlotCenter(slot);
    car.position.copy(center);
    // Car forward is +Z (south, towards the kerb) unless backed in.
    const yaw = backedIn ? Math.PI : 0;
    car.rotation.y = yaw;
    group.add(car);
    colliders.push({
      x: center.x,
      z: center.z,
      yaw,
      halfX: 0.9,
      halfY: 0.55,
      halfZ: 2.2,
      centerY: center.y + 0.65,
    });
  }

  return { group, colliders };
}

export interface CityData {
  group: THREE.Group;
  buildingColliders: BoxColliderSpec[];
  parkedCarColliders: BoxColliderSpec[];
}

/** Buildings, trees, lamps and parked cars around the track. */
export function buildCity(track: TrackData): CityData {
  const group = new THREE.Group();
  group.name = "city";
  const buildings = buildBuildings(track);
  const parkedCars = buildParkedCars();
  group.add(buildings.group);
  group.add(buildTrees(track));
  group.add(buildLamps(track));
  group.add(parkedCars.group);
  return {
    group,
    buildingColliders: buildings.colliders,
    parkedCarColliders: parkedCars.colliders,
  };
}
