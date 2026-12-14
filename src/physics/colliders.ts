import * as THREE from "three";
import RAPIER from "@dimforge/rapier3d-compat";
import { BARRIER, getPathFrame, isParkingGap, type TrackPath } from "../world/track";

/**
 * Static collider specs mirroring visual objects (buildings, parked cars).
 * `yaw` rotates local +Z onto the object's tangent axis; half extents are
 * in that rotated frame (halfX = radial/side, halfZ = along-tangent/front).
 */
export interface BoxColliderSpec {
  x: number;
  z: number;
  yaw: number;
  halfX: number;
  halfY: number;
  halfZ: number;
  centerY: number;
}

function createFixedBox(world: RAPIER.World, spec: BoxColliderSpec, friction: number) {
  const halfYaw = spec.yaw / 2;
  const body = world.createRigidBody(
    RAPIER.RigidBodyDesc.fixed()
      .setTranslation(spec.x, spec.centerY, spec.z)
      .setRotation({ x: 0, y: Math.sin(halfYaw), z: 0, w: Math.cos(halfYaw) }),
  );
  world.createCollider(
    RAPIER.ColliderDesc.cuboid(spec.halfX, spec.halfY, spec.halfZ).setFriction(friction),
    body,
  );
}

/** Create one fixed cuboid collider per spec (buildings, parked cars). */
export function createBoxColliders(world: RAPIER.World, specs: ReadonlyArray<BoxColliderSpec>) {
  for (const spec of specs) createFixedBox(world, spec, 0.9);
}

/**
 * Guardrail colliders along both edges of the circuit, matching the visual
 * barrier walls in track.ts (same sampling and parking-gap logic).
 */
export function createBarrierColliders(world: RAPIER.World, path: TrackPath) {
  for (const side of [1, -1]) {
    for (let d = 0; d < path.length; d += BARRIER.sampleStep) {
      const a = getPathFrame(path, d, side * BARRIER.offset).position;
      const b = getPathFrame(path, d + BARRIER.sampleStep, side * BARRIER.offset).position;
      const mid = new THREE.Vector3((a.x + b.x) / 2, 0, (a.z + b.z) / 2);
      if (isParkingGap(mid, side)) continue;

      const segLen = a.distanceTo(b);
      const yaw = Math.atan2(b.x - a.x, b.z - a.z);
      createFixedBox(
        world,
        {
          x: mid.x,
          z: mid.z,
          yaw,
          halfX: BARRIER.thickness / 2,
          halfY: BARRIER.height / 2,
          halfZ: segLen / 2 + 0.35,
          centerY: BARRIER.height / 2,
        },
        0.7,
      );
    }
  }
}
