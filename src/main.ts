import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import RAPIER from "@dimforge/rapier3d-compat";
import { buildTrack, PARKING_LOT, getParkingSlotCenter, getPathFrame, resamplePath, TRACK } from "./world/track";
import { createBoxColliders, createBarrierColliders } from "./physics/colliders";
import { buildCity } from "./world/city";
import { buildPlayerCar, CHASSIS_ORIGIN_Y, type PlayerCarMesh } from "./vehicles/car";
import { RapierVehicle, type DriveInput } from "./vehicles/raycastVehicle";
import { Autopilot, type VehiclePose } from "./ai/autopilot";
import "./style.css";

await RAPIER.init();

const container = document.getElementById("app");
if (!container) throw new Error("Missing #app container");

const renderer = new THREE.WebGLRenderer({ antialias: true });
// Cap at 1.5: at devicePixelRatio 2-3 the fragment cost dominates on phones.
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
container.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x9fc9e8);
scene.fog = new THREE.Fog(0xbfd9e8, 220, 520);

const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.5, 1200);

const hemi = new THREE.HemisphereLight(0xcfe8ff, 0x6b7c5e, 1.15);
scene.add(hemi);

const sun = new THREE.DirectionalLight(0xfff2d9, 2.2);
sun.position.set(85, 130, 45);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
sun.shadow.camera.left = -120;
sun.shadow.camera.right = 120;
sun.shadow.camera.top = 120;
sun.shadow.camera.bottom = -120;
sun.shadow.camera.near = 10;
sun.shadow.camera.far = 400;
sun.shadow.bias = -0.0004;
scene.add(sun);

// Track and surrounding city dressing.
const track = buildTrack();
scene.add(track.group);
const city = buildCity(track);
scene.add(city.group);

// ---------------------------------------------------------------------------
// Physics world: flat ground collider (top face at asphalt height y=0.035)
// plus the player vehicle with raycast suspension.
// ---------------------------------------------------------------------------

const physicsWorld = new RAPIER.World({ x: 0, y: -9.81, z: 0 });
const FIXED_DT = 1 / 60;
physicsWorld.timestep = FIXED_DT;

const groundBody = physicsWorld.createRigidBody(
  RAPIER.RigidBodyDesc.fixed().setTranslation(0, 0.035 - 0.5, 0),
);
physicsWorld.createCollider(
  RAPIER.ColliderDesc.cuboid(200, 0.5, 160).setFriction(1.0),
  groundBody,
);

// Static world colliders: buildings, parked cars, and guardrail barriers
// (with the parking entrance gap on the bottom straight).
createBoxColliders(physicsWorld, city.buildingColliders);
createBoxColliders(physicsWorld, city.parkedCarColliders);
createBarrierColliders(physicsWorld, track.path);

const start = track.start;
const vehicle = new RapierVehicle(physicsWorld, {
  x: start.position.x,
  y: 0.035 + CHASSIS_ORIGIN_Y + 0.25, // small drop so the suspension settles
  z: start.position.z,
  yaw: start.yaw,
});
const playerCar = buildPlayerCar(0x2563eb);
scene.add(playerCar.group);

// Autopilot following the track's right-lane waypoints (toggle: T / AUTO button).
// Parking target: slot 7 (free; slots 1, 3, 6, 9, 12 have parked cars).
const autopilot = new Autopilot(physicsWorld, vehicle.chassis, track.waypoints, getParkingSlotCenter(7));
autopilot.setDebugRecording(true);

// Sensor visualisation: the player's lidar rays as coloured lines
// (blue = clear, red = dynamic obstacle, orange = fixed wall/building).
// Toggle with L. This is literally all the autopilot can "see".
const MAX_SENSOR_RAYS = 22; // 19-ray fan + 2 side rays + 1 rear ray
const sensorLinePositions = new Float32Array(MAX_SENSOR_RAYS * 2 * 3);
const sensorLineColors = new Float32Array(MAX_SENSOR_RAYS * 2 * 3);
const sensorPositionAttribute = new THREE.BufferAttribute(sensorLinePositions, 3);
const sensorColorAttribute = new THREE.BufferAttribute(sensorLineColors, 3);
const sensorLineGeometry = new THREE.BufferGeometry();
sensorLineGeometry.setAttribute("position", sensorPositionAttribute);
sensorLineGeometry.setAttribute("color", sensorColorAttribute);
const sensorLines = new THREE.LineSegments(
  sensorLineGeometry,
  new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.85 }),
);
sensorLines.frustumCulled = false;
scene.add(sensorLines);
let sensorLinesVisible = true;

function updateSensorLines() {
  // Rays only refresh while the autopilot computes; hide stale lines in manual.
  sensorLines.visible = sensorLinesVisible && autopilotEnabled;
  if (!sensorLinesVisible || !autopilotEnabled) return;
  const rays = autopilot.debugRays;
  const n = Math.min(rays.length, MAX_SENSOR_RAYS);
  for (let i = 0; i < n; i++) {
    const r = rays[i];
    const p = i * 6;
    sensorLinePositions[p] = r.ox;
    sensorLinePositions[p + 1] = r.oy;
    sensorLinePositions[p + 2] = r.oz;
    sensorLinePositions[p + 3] = r.ex;
    sensorLinePositions[p + 4] = r.ey;
    sensorLinePositions[p + 5] = r.ez;
    const c = r.hit ? (r.fixed ? [1, 0.55, 0.1] : [1, 0.15, 0.15]) : [0.1, 0.7, 1];
    sensorLineColors[p] = c[0];
    sensorLineColors[p + 1] = c[1];
    sensorLineColors[p + 2] = c[2];
    sensorLineColors[p + 3] = c[0];
    sensorLineColors[p + 4] = c[1];
    sensorLineColors[p + 5] = c[2];
  }
  sensorLineGeometry.setDrawRange(0, n * 2);
  sensorPositionAttribute.needsUpdate = true;
  sensorColorAttribute.needsUpdate = true;
}

let autopilotEnabled = false;
const autoToggleButton = document.getElementById("autoToggle");
const parkToggleButton = document.getElementById("parkToggle");

function poseOfVehicle(v: RapierVehicle): VehiclePose {
  const t = v.chassis.translation();
  const r = v.chassis.rotation();
  // Forward (+Z local) in world XZ, as a heading angle.
  const fx = 2 * (r.x * r.z + r.w * r.y);
  const fz = 1 - 2 * (r.x * r.x + r.y * r.y);
  return { x: t.x, z: t.z, yaw: Math.atan2(fx, fz), speed: v.forwardSpeed };
}

function currentPose(): VehiclePose {
  return poseOfVehicle(vehicle);
}

function setAutopilotEnabled(enabled: boolean) {
  autopilotEnabled = enabled;
  if (autoToggleButton) {
    autoToggleButton.textContent = enabled ? "AUTO: ON" : "AUTO: OFF";
    autoToggleButton.classList.toggle("active", enabled);
  }
}

function setAutopilot(enabled: boolean) {
  setAutopilotEnabled(enabled);
  if (enabled) autopilot.requestTrack(currentPose());
}
autoToggleButton?.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  setAutopilot(!autopilotEnabled);
});
parkToggleButton?.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  // Enable without requestTrack: toggleParking itself handles the
  // parked -> exiting transition. Calling both used to cancel the exit.
  if (!autopilotEnabled) setAutopilotEnabled(true);
  autopilot.toggleParking(currentPose());
});

// Traffic cars: same Rapier vehicle + autopilot stack as the player, at
// capped speeds, spawned around the loop. They have real dynamic colliders,
// so the player can collide with them (and their sensors brake for the
// player when following behind).
interface TrafficCar {
  vehicle: RapierVehicle;
  mesh: PlayerCarMesh;
  autopilot: Autopilot;
}
const trafficCars: TrafficCar[] = [];
[0.28, 0.52, 0.76].forEach((fraction, i) => {
  const frame = getPathFrame(track.path, track.length * fraction, TRACK.laneOffset);
  const trafficVehicle = new RapierVehicle(physicsWorld, {
    x: frame.position.x,
    y: 0.035 + CHASSIS_ORIGIN_Y + 0.4,
    z: frame.position.z,
    yaw: frame.yaw,
  });
  const mesh = buildPlayerCar([0xf59e0b, 0x10b981, 0xef4444][i]);
  scene.add(mesh.group);
  const trafficAutopilot = new Autopilot(physicsWorld, trafficVehicle.chassis, track.waypoints, undefined, {
    maxSpeed: 9 + i,
  });
  trafficAutopilot.reset(poseOfVehicle(trafficVehicle));
  trafficCars.push({ vehicle: trafficVehicle, mesh, autopilot: trafficAutopilot });
});

// Oncoming cars: two-way traffic in the opposite lane (left lane, reversed
// loop direction). They never overtake; they brake and hold if the player
// enters their lane head-on, and the player's autopilot aborts its own
// overtakes while they are approaching in the adjacent lane.
{
  const oncomingWaypoints = resamplePath(track.path, 5, -TRACK.laneOffset).reverse();
  [0.18, 0.62].forEach((fraction, i) => {
    const frame = getPathFrame(track.path, track.length * fraction, -TRACK.laneOffset);
    const oncomingVehicle = new RapierVehicle(physicsWorld, {
      x: frame.position.x,
      y: 0.035 + CHASSIS_ORIGIN_Y + 0.4,
      z: frame.position.z,
      yaw: frame.yaw + Math.PI,
    });
    const mesh = buildPlayerCar([0x8b5cf6, 0x06b6d4][i]);
    scene.add(mesh.group);
    const oncomingAutopilot = new Autopilot(
      physicsWorld,
      oncomingVehicle.chassis,
      oncomingWaypoints,
      undefined,
      { maxSpeed: 9, allowOvertake: false },
    );
    oncomingAutopilot.reset(poseOfVehicle(oncomingVehicle));
    trafficCars.push({ vehicle: oncomingVehicle, mesh, autopilot: oncomingAutopilot });
  });
}

const trafficQuat = new THREE.Quaternion();
/** Blink a car's indicators on the requested side (~1.25 Hz). */
function applySignal(mesh: PlayerCarMesh, side: "left" | "right" | "off", now: number) {
  const on = (now / 400) % 2 < 1;
  mesh.signals.left.emissiveIntensity = side === "left" && on ? 3 : 0.05;
  mesh.signals.right.emissiveIntensity = side === "right" && on ? 3 : 0.05;
}

function syncTrafficCar(car: { vehicle: RapierVehicle; mesh: PlayerCarMesh }) {
  const t = car.vehicle.chassis.translation();
  const r = car.vehicle.chassis.rotation();
  trafficQuat.set(r.x, r.y, r.z, r.w);
  tmpOffset.set(0, -CHASSIS_ORIGIN_Y, 0).applyQuaternion(trafficQuat);
  car.mesh.group.position.set(t.x + tmpOffset.x, t.y + tmpOffset.y, t.z + tmpOffset.z);
  car.mesh.group.quaternion.copy(trafficQuat);
  car.mesh.wheels.forEach((wheel, i) => {
    const state = car.vehicle.wheelState(i);
    wheel.steerGroup.rotation.y = state.steering;
    wheel.travelGroup.position.y = -state.suspensionLength;
    wheel.spinGroup.rotation.x = state.rotation % (Math.PI * 2);
  });
}

// Broken-down car stopped in the right lane on the bottom straight, ~38 m
// ahead of the player spawn — the test obstacle for polite stopping and
// overtaking. Its suspension settles normally (controller updated with zero
// drive input and brake held); hazard lamps blink in the render loop.
const brokenVehicle = new RapierVehicle(physicsWorld, {
  x: -20,
  y: 0.035 + CHASSIS_ORIGIN_Y + 0.25,
  z: 48.5,
  yaw: -Math.PI / 2, // facing west, same direction as traffic
});
const brokenMesh = buildPlayerCar(0x6b7280);
scene.add(brokenMesh.group);
const brokenCar = { vehicle: brokenVehicle, mesh: brokenMesh };
// The broken car's own indicator lamps blink as hazards (see animate).

// ---------------------------------------------------------------------------
// Input: keyboard + touch buttons
// ---------------------------------------------------------------------------

const keys = new Set<string>();
const touch = { gas: false, brake: false };
/** Steering slider value on screen: -1 (left) .. 1 (right). */
let sliderValue = 0;

let cameraMode: "chase" | "orbit" = "chase";

window.addEventListener("keydown", (event) => {
  const key = event.key.toLowerCase();
  if (["arrowup", "arrowdown", "arrowleft", "arrowright", " "].includes(key)) {
    event.preventDefault();
  }
  if (key === "c" && !event.repeat) {
    toggleCameraMode();
  }
  if (key === "t" && !event.repeat) {
    setAutopilot(!autopilotEnabled);
  }
  if (key === "p" && !event.repeat) {
    if (!autopilotEnabled) setAutopilotEnabled(true);
    autopilot.toggleParking(currentPose());
  }
  if (key === "l" && !event.repeat) {
    sensorLinesVisible = !sensorLinesVisible;
  }
  keys.add(key);
});
window.addEventListener("keyup", (event) => {
  keys.delete(event.key.toLowerCase());
});

// ---------------------------------------------------------------------------
// Touch controls with per-pointer tracking so several fingers can be used at
// once (e.g. hold the steering slider while pressing GAS with another thumb).
// Each control remembers which pointerId owns it; releases from other
// pointers are ignored.
// ---------------------------------------------------------------------------

const steerSlider = document.getElementById("steerSlider");
const steerThumb = document.getElementById("steerThumb");
let sliderPointerId: number | null = null;

function setSliderValue(value: number, animateReturn = false) {
  sliderValue = Math.min(1, Math.max(-1, value));
  if (!steerSlider || !steerThumb) return;
  const rect = steerSlider.getBoundingClientRect();
  const maxTravel = Math.max(10, rect.width / 2 - 35);
  steerThumb.classList.toggle("returning", animateReturn);
  if (animateReturn) void steerThumb.offsetWidth; // flush styles so the transition runs
  steerThumb.style.left = `${rect.width / 2 + sliderValue * maxTravel}px`;
  steerSlider.setAttribute("aria-valuenow", sliderValue.toFixed(2));
}

function sliderValueFromClientX(clientX: number): number {
  if (!steerSlider) return 0;
  const rect = steerSlider.getBoundingClientRect();
  const maxTravel = Math.max(10, rect.width / 2 - 35);
  return (clientX - (rect.left + rect.width / 2)) / maxTravel;
}

if (steerSlider) {
  steerSlider.addEventListener("pointerdown", (event) => {
    if (sliderPointerId !== null) return;
    sliderPointerId = event.pointerId;
    try {
      steerSlider.setPointerCapture(event.pointerId);
    } catch {
      // Pointer already gone; the move/up handlers will simply not fire.
    }
    event.preventDefault();
    setSliderValue(sliderValueFromClientX(event.clientX));
  });
  steerSlider.addEventListener("pointermove", (event) => {
    if (event.pointerId !== sliderPointerId) return;
    setSliderValue(sliderValueFromClientX(event.clientX));
  });
  const releaseSlider = (event: PointerEvent) => {
    if (event.pointerId !== sliderPointerId) return;
    sliderPointerId = null;
    setSliderValue(0, true);
  };
  steerSlider.addEventListener("pointerup", releaseSlider);
  steerSlider.addEventListener("pointercancel", releaseSlider);
  steerSlider.addEventListener("contextmenu", (event) => event.preventDefault());
  setSliderValue(0);
}

document.querySelectorAll<HTMLButtonElement>("[data-drive]").forEach((button) => {
  const name = button.dataset.drive as keyof typeof touch | undefined;
  if (!name) return;
  let activePointerId: number | null = null;

  const release = (event: PointerEvent) => {
    if (event.pointerId !== activePointerId) return;
    activePointerId = null;
    touch[name] = false;
  };

  button.addEventListener("pointerdown", (event) => {
    if (activePointerId !== null) return;
    activePointerId = event.pointerId;
    try {
      button.setPointerCapture(event.pointerId);
    } catch {
      // Pointer already gone; the up/cancel handlers will simply not fire.
    }
    event.preventDefault();
    touch[name] = true;
  });
  button.addEventListener("pointerup", release);
  button.addEventListener("pointercancel", release);
  button.addEventListener("lostpointercapture", release);
  button.addEventListener("contextmenu", (event) => event.preventDefault());
});

function readInput(): DriveInput {
  const forward = keys.has("w") || keys.has("arrowup") || touch.gas;
  const backward = keys.has("s") || keys.has("arrowdown") || touch.brake;
  const left = keys.has("a") || keys.has("arrowleft");
  const right = keys.has("d") || keys.has("arrowright");

  let throttle = 0;
  let brake = 0;
  if (forward) throttle = 1;
  if (keys.has(" ")) brake = 1;
  if (backward) {
    // S / brake button: brake while moving forward, reverse from a standstill.
    if (vehicle.forwardSpeed > 0.8) brake = 1;
    else throttle = -1;
  }

  // Rapier positive steering turns toward local +X, which is screen-left in
  // the chase camera. Keyboard left therefore maps to +1, and the on-screen
  // slider (positive = dragged right) is negated to match.
  const keyboardSteer = (left ? 1 : 0) + (right ? -1 : 0);
  const steer = Math.min(1, Math.max(-1, keyboardSteer - sliderValue));
  return { throttle, brake, steer };
}

// ---------------------------------------------------------------------------
// HUD
// ---------------------------------------------------------------------------

const stats = document.getElementById("stats");
if (stats) {
  stats.textContent = `${track.length.toFixed(0)} m loop · ${track.waypoints.length} autopilot waypoints · 3 checkpoints · ${PARKING_LOT.slotCount} parking slots`;
}
const speedElement = document.getElementById("speed");
let lastShownSpeedText = "";

// ---------------------------------------------------------------------------
// Cameras: chase (default) and free orbit overview (key C)
// ---------------------------------------------------------------------------

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.minDistance = 18;
controls.maxDistance = 360;
controls.maxPolarAngle = Math.PI * 0.46;
controls.autoRotateSpeed = 0.45;
controls.enabled = false;
// Stop the slow showcase rotation as soon as the user grabs the scene.
controls.addEventListener("start", () => {
  controls.autoRotate = false;
});

const camOffset = new THREE.Vector3(0, 4.3, -9.5); // behind the car (forward = +Z)
const lookSmoothed = new THREE.Vector3();
const tmpOffset = new THREE.Vector3();
const tmpVector = new THREE.Vector3();

function placeCameraBehindCar(snap: boolean, frameDt = 1 / 60) {
  // Uses the interpolated render pose (renderPosition/renderQuaternion below),
  // so the chase camera follows the same smoothed transform as the car mesh.
  tmpOffset.copy(camOffset).applyQuaternion(renderQuaternion);
  tmpVector.copy(renderPosition).add(tmpOffset);
  if (snap) camera.position.copy(tmpVector);
  else camera.position.lerp(tmpVector, 1 - Math.exp(-5 * frameDt));
}

function toggleCameraMode() {
  if (cameraMode === "chase") {
    cameraMode = "orbit";
    controls.enabled = true;
    controls.autoRotate = true;
    camera.position.set(108, 88, 124);
    controls.target.set(0, 0, 0);
  } else {
    cameraMode = "chase";
    controls.enabled = false;
    placeCameraBehindCar(true);
  }
}

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// ---------------------------------------------------------------------------
// Main loop: fixed-step physics, visual sync, camera, render
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Render interpolation between the previous and current physics states.
// Physics runs at a fixed 60 Hz while displays refresh at 90/120 Hz (or dip
// below 60 under load); without interpolation the car pose repeats and then
// jumps, which reads as stutter. Interpolating with alpha =
// accumulator / FIXED_DT gives a smooth pose on every rendered frame.
// ---------------------------------------------------------------------------

interface PoseSnapshot {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
}

interface WheelSnapshot {
  steering: number;
  suspensionLength: number;
  rotation: number;
}

const makePose = (): PoseSnapshot => ({
  position: new THREE.Vector3(),
  quaternion: new THREE.Quaternion(),
});
const makeWheels = (): WheelSnapshot[] =>
  playerCar.wheels.map(() => ({ steering: 0, suspensionLength: 0, rotation: 0 }));

const prevPose = makePose();
const currPose = makePose();
const prevWheels = makeWheels();
const currWheels = makeWheels();
const renderPosition = new THREE.Vector3();
const renderQuaternion = new THREE.Quaternion();

function capturePhysicsPose(pose: PoseSnapshot, wheels: WheelSnapshot[]) {
  const t = vehicle.chassis.translation();
  const r = vehicle.chassis.rotation();
  pose.position.set(t.x, t.y, t.z);
  pose.quaternion.set(r.x, r.y, r.z, r.w);
  wheels.forEach((wheel, i) => {
    const state = vehicle.wheelState(i);
    wheel.steering = state.steering;
    wheel.suspensionLength = state.suspensionLength;
    wheel.rotation = state.rotation;
  });
}

function copyPose(fromPose: PoseSnapshot, toPose: PoseSnapshot, fromWheels: WheelSnapshot[], toWheels: WheelSnapshot[]) {
  toPose.position.copy(fromPose.position);
  toPose.quaternion.copy(fromPose.quaternion);
  fromWheels.forEach((wheel, i) => {
    toWheels[i].steering = wheel.steering;
    toWheels[i].suspensionLength = wheel.suspensionLength;
    toWheels[i].rotation = wheel.rotation;
  });
}

capturePhysicsPose(currPose, currWheels);
copyPose(currPose, prevPose, currWheels, prevWheels);

function syncVehicleMesh(alpha: number) {
  renderPosition.lerpVectors(prevPose.position, currPose.position, alpha);
  renderQuaternion.copy(prevPose.quaternion).slerp(currPose.quaternion, alpha);

  // The physics body frame origin sits CHASSIS_ORIGIN_Y above the visual
  // car frame origin (ground centre), so offset along the body quaternion.
  tmpOffset.set(0, -CHASSIS_ORIGIN_Y, 0).applyQuaternion(renderQuaternion);
  playerCar.group.position.copy(renderPosition).add(tmpOffset);
  playerCar.group.quaternion.copy(renderQuaternion);

  playerCar.wheels.forEach((wheel, i) => {
    const prev = prevWheels[i];
    const curr = currWheels[i];
    wheel.steerGroup.rotation.y = prev.steering + (curr.steering - prev.steering) * alpha;
    wheel.travelGroup.position.y =
      -(prev.suspensionLength + (curr.suspensionLength - prev.suspensionLength) * alpha);
    wheel.spinGroup.rotation.x =
      (prev.rotation + (curr.rotation - prev.rotation) * alpha) % (Math.PI * 2);
  });
}
syncVehicleMesh(1);
placeCameraBehindCar(true);
lookSmoothed.copy(playerCar.group.position);

let lastTime = performance.now();
let accumulator = 0;

function animate(now: number) {
  requestAnimationFrame(animate);
  const frameDt = Math.min((now - lastTime) / 1000, 0.1);
  lastTime = now;

  const input = readInput();
  accumulator += frameDt;
  while (accumulator >= FIXED_DT) {
    copyPose(currPose, prevPose, currWheels, prevWheels);
    const stepInput = autopilotEnabled ? autopilot.compute(currentPose(), FIXED_DT) : input;
    vehicle.update(stepInput, FIXED_DT);
    for (const car of trafficCars) {
      car.vehicle.update(car.autopilot.compute(poseOfVehicle(car.vehicle), FIXED_DT), FIXED_DT);
    }
    brokenVehicle.update({ throttle: 0, brake: 1, steer: 0 }, FIXED_DT);
    physicsWorld.step();
    capturePhysicsPose(currPose, currWheels);
    accumulator -= FIXED_DT;
  }
  syncVehicleMesh(THREE.MathUtils.clamp(accumulator / FIXED_DT, 0, 1));
  trafficCars.forEach(syncTrafficCar);
  syncTrafficCar(brokenCar);
  updateSensorLines();

  // Indicators: autopilot intent when enabled, otherwise the driver's
  // slider/keys (screen-right = right signal).
  let playerSignalSide: "left" | "right" | "off";
  if (autopilotEnabled) {
    playerSignalSide = autopilot.signalSide();
  } else if (sliderValue > 0.15 || keys.has("d") || keys.has("arrowright")) {
    playerSignalSide = "right";
  } else if (sliderValue < -0.15 || keys.has("a") || keys.has("arrowleft")) {
    playerSignalSide = "left";
  } else {
    playerSignalSide = "off";
  }
  applySignal(playerCar, playerSignalSide, now);
  for (const car of trafficCars) applySignal(car.mesh, car.autopilot.signalSide(), now);

  if (cameraMode === "chase") {
    placeCameraBehindCar(false, frameDt);
    // Look slightly ahead of the car along its facing (+Z local).
    tmpVector.set(0, 1.1, 7).applyQuaternion(playerCar.group.quaternion).add(playerCar.group.position);
    lookSmoothed.lerp(tmpVector, 1 - Math.exp(-10 * Math.max(frameDt, 1 / 240)));
    camera.lookAt(lookSmoothed);
  } else {
    controls.update();
  }

  const modeLabel = !autopilotEnabled
    ? "MANUAL"
    : autopilot.mode === "track"
      ? "AUTO"
      : autopilot.mode === "parking"
        ? "PARKING"
        : autopilot.mode === "parked"
          ? "PARKED"
          : "EXITING";
  const speedText = `${Math.round(vehicle.speedKmh)} km/h · ${modeLabel}`;
  if (speedText !== lastShownSpeedText) {
    lastShownSpeedText = speedText;
    if (speedElement) speedElement.textContent = speedText;
    if (parkToggleButton) {
      parkToggleButton.textContent =
        autopilot.mode === "parked"
          ? "EXIT SLOT"
          : autopilot.mode === "parking"
            ? "CANCEL PARK"
            : autopilot.mode === "exiting"
              ? "EXITING…"
              : "PARK";
      parkToggleButton.classList.toggle(
        "active",
        autopilot.mode === "parking" || autopilot.mode === "parked",
      );
    }
  }

  // Broken-down car: both indicators blink as hazards (~1.1 Hz).
  const hazardsOn = (now / 450) % 2 < 1;
  brokenMesh.signals.left.emissiveIntensity = hazardsOn ? 2.5 : 0.05;
  brokenMesh.signals.right.emissiveIntensity = hazardsOn ? 2.5 : 0.05;

  renderer.render(scene, camera);
}
requestAnimationFrame(animate);
