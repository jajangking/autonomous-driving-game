import * as THREE from "three";

/**
 * Low-poly car built from boxes/cylinders. Forward is +Z, origin at ground
 * centre. `buildCar` gives a static car (parked cars); `buildPlayerCar`
 * gives a car whose wheels can steer, spin and travel with the suspension
 * (driven by the Rapier raycast vehicle controller).
 */

// Shared vehicle geometry (metres). The physics vehicle uses the same layout.
export const WHEEL_RADIUS = 0.35;
export const SUSPENSION_REST_LENGTH = 0.45;
/** Height of the suspension top mounts in the visual frame (origin at ground). */
export const WHEEL_MOUNT_Y = 0.75;
/** Height of the physics body-frame origin in the visual frame (chassis centre). */
export const CHASSIS_ORIGIN_Y = 0.6;

/** Wheel layout in visual-frame XZ. Order matters: physics uses the same order. */
export const WHEEL_LAYOUT = [
  { x: 0.85, z: 1.45, steered: true }, // front, +X side
  { x: -0.85, z: 1.45, steered: true }, // front, -X side
  { x: 0.85, z: -1.45, steered: false }, // rear, +X side
  { x: -0.85, z: -1.45, steered: false }, // rear, -X side
] as const;

function buildBodyAndCabin(color: number): {
  group: THREE.Group;
  leftSignal: THREE.MeshStandardMaterial;
  rightSignal: THREE.MeshStandardMaterial;
} {
  const group = new THREE.Group();

  const bodyMat = new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.35 });
  const glassMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.25, metalness: 0.2 });

  // Lower body
  const body = new THREE.Mesh(new THREE.BoxGeometry(1.8, 0.55, 4.4), bodyMat);
  body.position.y = 0.62;
  body.castShadow = true;
  group.add(body);

  // Cabin
  const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.62, 0.52, 2.1), glassMat);
  cabin.position.set(0, 1.12, -0.25);
  cabin.castShadow = true;
  group.add(cabin);

  // Headlights (front, +Z) and taillights (rear, -Z)
  const headMat = new THREE.MeshStandardMaterial({
    color: 0xfff6c9,
    emissive: 0xffe9a3,
    emissiveIntensity: 0.6,
    roughness: 0.4,
  });
  const tailMat = new THREE.MeshStandardMaterial({
    color: 0xb91c1c,
    emissive: 0x7f1d1d,
    emissiveIntensity: 0.5,
    roughness: 0.4,
  });
  const lightGeo = new THREE.BoxGeometry(0.42, 0.14, 0.06);
  for (const x of [-0.58, 0.58]) {
    const head = new THREE.Mesh(lightGeo, headMat);
    head.position.set(x, 0.72, 2.21);
    group.add(head);
    const tail = new THREE.Mesh(lightGeo, tailMat);
    tail.position.set(x, 0.72, -2.21);
    group.add(tail);
  }

  // Indicator (turn signal) lamps: left = local +X side, right = local -X.
  const makeSignalMat = () =>
    new THREE.MeshStandardMaterial({
      color: 0x92400e,
      emissive: 0xff9500,
      emissiveIntensity: 0.05,
      roughness: 0.4,
    });
  const leftSignal = makeSignalMat();
  const rightSignal = makeSignalMat();
  const signalGeo = new THREE.BoxGeometry(0.32, 0.13, 0.06);
  for (const [mat, x] of [
    [leftSignal, 0.62],
    [rightSignal, -0.62],
  ] as const) {
    for (const z of [2.21, -2.21]) {
      const lamp = new THREE.Mesh(signalGeo, mat);
      lamp.position.set(x, 0.88, z);
      group.add(lamp);
    }
  }

  return { group, leftSignal, rightSignal };
}

function createWheelMesh(): THREE.Group {
  const wheel = new THREE.Group();

  const tyreGeo = new THREE.CylinderGeometry(WHEEL_RADIUS, WHEEL_RADIUS, 0.25, 14);
  tyreGeo.rotateZ(Math.PI / 2); // cylinder axis along X (the axle)
  const tyre = new THREE.Mesh(
    tyreGeo,
    new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.95 }),
  );
  tyre.castShadow = true;
  wheel.add(tyre);

  // Hub spoke so the rotation is visible (in the YZ plane, axle = X).
  const spoke = new THREE.Mesh(
    new THREE.BoxGeometry(0.27, WHEEL_RADIUS * 1.7, 0.1),
    new THREE.MeshStandardMaterial({ color: 0xd1d5db, roughness: 0.5, metalness: 0.4 }),
  );
  wheel.add(spoke);

  return wheel;
}

/** Static car for parked cars and flavour traffic. */
export function buildCar(color = 0x3b82f6): THREE.Group {
  const { group: car } = buildBodyAndCabin(color);
  const wheelGeo = new THREE.CylinderGeometry(WHEEL_RADIUS, WHEEL_RADIUS, 0.25, 14);
  wheelGeo.rotateZ(Math.PI / 2);
  const tyreMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.95 });
  for (const { x, z } of WHEEL_LAYOUT) {
    const wheel = new THREE.Mesh(wheelGeo, tyreMat);
    wheel.position.set(x, WHEEL_RADIUS, z);
    wheel.castShadow = true;
    car.add(wheel);
  }
  return car;
}

export interface PlayerWheelMesh {
  /** At the suspension top mount; rotation.y = steering angle. */
  steerGroup: THREE.Group;
  /** Moves along Y by -suspensionLength. */
  travelGroup: THREE.Group;
  /** rotation.x = rolling angle. */
  spinGroup: THREE.Group;
}

export interface PlayerCarMesh {
  group: THREE.Group;
  /** Same order as WHEEL_LAYOUT / RapierVehicle wheels. */
  wheels: PlayerWheelMesh[];
  /** Indicator lamp materials; set emissiveIntensity to blink them. */
  signals: {
    left: THREE.MeshStandardMaterial;
    right: THREE.MeshStandardMaterial;
  };
}

/** Car with independently steered/spinning/suspended wheels, for the player. */
export function buildPlayerCar(color = 0x2563eb): PlayerCarMesh {
  const { group, leftSignal, rightSignal } = buildBodyAndCabin(color);
  const wheels: PlayerWheelMesh[] = [];

  for (const layout of WHEEL_LAYOUT) {
    const steerGroup = new THREE.Group();
    steerGroup.position.set(layout.x, WHEEL_MOUNT_Y, layout.z);

    const travelGroup = new THREE.Group();
    travelGroup.position.y = -SUSPENSION_REST_LENGTH;

    const spinGroup = new THREE.Group();
    spinGroup.add(createWheelMesh());

    travelGroup.add(spinGroup);
    steerGroup.add(travelGroup);
    group.add(steerGroup);

    wheels.push({ steerGroup, travelGroup, spinGroup });
  }

  return { group, wheels, signals: { left: leftSignal, right: rightSignal } };
}
