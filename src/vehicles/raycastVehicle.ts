import RAPIER from "@dimforge/rapier3d-compat";
import {
  CHASSIS_ORIGIN_Y,
  SUSPENSION_REST_LENGTH,
  WHEEL_LAYOUT,
  WHEEL_MOUNT_Y,
  WHEEL_RADIUS,
} from "./car";

/**
 * Player vehicle on Rapier's built-in `DynamicRayCastVehicleController`
 * (Bullet-style raycast vehicle: one suspension ray per wheel, spring/damper
 * suspension, tyre grip, engine force and braking applied per wheel).
 *
 * Tuning values were validated headlessly in Node (settle height, sag,
 * acceleration and braking) for a 1200 kg chassis on a flat ground plane.
 *
 * Frame conventions:
 * - Chassis body frame = visual car frame shifted up by CHASSIS_ORIGIN_Y.
 * - Forward = local +Z, up = local +Y.
 * - Positive steering turns the car toward local +X. Note that in the chase
 *   camera (behind the car, looking along +Z) local +X appears on the LEFT
 *   of the screen, so keyboard mapping negates it (see main.ts).
 * - Positive engine force drives the car toward +Z (axle axis -X, verified
 *   by simulation; with axle +X the same force drives it backwards).
 */
export interface DriveInput {
  /** -1 (full reverse) .. 1 (full throttle). */
  throttle: number;
  /** 0..1 brake demand. */
  brake: number;
  /** -1..1 steering demand, positive toward local +X. */
  steer: number;
}

export interface WheelVisualState {
  steering: number;
  suspensionLength: number;
  rotation: number;
  inContact: boolean;
}

// Tuning (Bullet-style units, scaled by chassis mass internally).
// Stiffness 30 (down from 50) gives visible suspension sag and body roll;
// validated headlessly for settle height, roll in a steady turn, and braking.
const SUSPENSION_STIFFNESS = 30;
const SUSPENSION_COMPRESSION_DAMPING = 3;
const SUSPENSION_RELAXATION_DAMPING = 5;
const MAX_SUSPENSION_TRAVEL = 0.35;
const ENGINE_FORCE_PER_WHEEL = 2200;
const REVERSE_FORCE_PER_WHEEL = 1100;
const BRAKE_PER_WHEEL = 35;
const TOP_SPEED_FOR_TAPER = 50; // m/s, engine force fades out towards this
const REVERSE_TOP_SPEED = 12; // m/s
const MAX_STEER_ANGLE = 0.55; // rad at rest, less at speed
const STEER_RESPONSE = 8; // 1/s exponential smoothing

const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, v));

/** Speed-sensitive steering limit (rad). Shared with the autopilot. */
export function maxSteerAngle(speed: number): number {
  return MAX_STEER_ANGLE / (1 + Math.abs(speed) * 0.1);
}
const moveToward = (current: number, target: number, maxDelta: number) =>
  current + clamp(target - current, -maxDelta, maxDelta);

export class RapierVehicle {
  readonly chassis: RAPIER.RigidBody;
  private readonly controller: RAPIER.DynamicRayCastVehicleController;
  private readonly excludeChassis: (collider: RAPIER.Collider) => boolean;
  private steeringAngle = 0;
  private smoothedThrottle = 0;
  private smoothedBrake = 0;

  constructor(world: RAPIER.World, spawn: { x: number; y: number; z: number; yaw: number }) {
    const halfYaw = spawn.yaw / 2;
    this.chassis = world.createRigidBody(
      RAPIER.RigidBodyDesc.dynamic()
        .setTranslation(spawn.x, spawn.y, spawn.z)
        .setRotation({ x: 0, y: Math.sin(halfYaw), z: 0, w: Math.cos(halfYaw) })
        .setLinearDamping(0.05)
        .setAngularDamping(0.15)
        .setCcdEnabled(true),
    );
    const chassisCollider = world.createCollider(
      RAPIER.ColliderDesc.cuboid(0.85, 0.3, 2.15).setMass(1200).setFriction(0.8),
      this.chassis,
    );
    // Cabin collider so other cars' sensor rays (at y=1.0) and physical
    // impacts register against the greenhouse, not just the low chassis
    // (whose top at ~0.91 m sits below the sensor ray height).
    world.createCollider(
      RAPIER.ColliderDesc.cuboid(0.78, 0.35, 1.05)
        .setTranslation(0, 0.52, -0.25)
        .setFriction(0.8),
      this.chassis,
    );

    this.controller = new RAPIER.DynamicRayCastVehicleController(
      this.chassis,
      world.broadPhase,
      world.narrowPhase,
      world.bodies,
      world.colliders,
    );
    this.controller.indexUpAxis = 1;
    this.controller.setIndexForwardAxis = 2;

    const mountY = WHEEL_MOUNT_Y - CHASSIS_ORIGIN_Y; // into the body frame
    WHEEL_LAYOUT.forEach((wheel, i) => {
      this.controller.addWheel(
        { x: wheel.x, y: mountY, z: wheel.z },
        { x: 0, y: -1, z: 0 }, // suspension direction (ray-cast direction)
        { x: -1, y: 0, z: 0 }, // axle axis; -X makes +engine force drive toward +Z
        SUSPENSION_REST_LENGTH,
        WHEEL_RADIUS,
      );
      this.controller.setWheelSuspensionStiffness(i, SUSPENSION_STIFFNESS);
      this.controller.setWheelSuspensionCompression(i, SUSPENSION_COMPRESSION_DAMPING);
      this.controller.setWheelSuspensionRelaxation(i, SUSPENSION_RELAXATION_DAMPING);
      this.controller.setWheelMaxSuspensionTravel(i, MAX_SUSPENSION_TRAVEL);
    });

    // Wheel rays must not hit the chassis collider itself.
    this.excludeChassis = (collider) => collider.handle !== chassisCollider.handle;
  }

  /** Current forward speed in m/s (positive = toward local +Z). */
  get forwardSpeed(): number {
    return this.controller.currentVehicleSpeed();
  }

  get speedKmh(): number {
    return Math.abs(this.forwardSpeed) * 3.6;
  }

  /** Apply drive inputs and step the vehicle controller (call before world.step()). */
  update(input: DriveInput, dt: number): void {
    const speed = this.forwardSpeed;

    // Ramp throttle/brake instead of stepping them: binary keyboard input
    // would otherwise pitch the chassis abruptly on launch and braking.
    const throttleTarget = clamp(input.throttle, -1, 1);
    const throttleRate = Math.abs(throttleTarget) > Math.abs(this.smoothedThrottle) ? 3.5 : 6;
    this.smoothedThrottle = moveToward(this.smoothedThrottle, throttleTarget, throttleRate * dt);
    const brakeTarget = clamp(input.brake, 0, 1);
    const brakeRate = brakeTarget > this.smoothedBrake ? 6 : 8;
    this.smoothedBrake = moveToward(this.smoothedBrake, brakeTarget, brakeRate * dt);

    const throttle = this.smoothedThrottle;
    let engineForce: number;
    if (throttle >= 0) {
      const taper = clamp(1 - Math.max(speed, 0) / TOP_SPEED_FOR_TAPER, 0, 1);
      engineForce = throttle * ENGINE_FORCE_PER_WHEEL * taper;
    } else {
      const taper = clamp(1 - Math.max(-speed, 0) / REVERSE_TOP_SPEED, 0, 1);
      engineForce = throttle * REVERSE_FORCE_PER_WHEEL * taper;
    }
    const brakeForce = this.smoothedBrake * BRAKE_PER_WHEEL;

    // Speed-sensitive steering, exponentially smoothed towards the demand.
    const maxSteer = maxSteerAngle(speed);
    const targetSteer = clamp(input.steer, -1, 1) * maxSteer;
    this.steeringAngle += (targetSteer - this.steeringAngle) * (1 - Math.exp(-STEER_RESPONSE * dt));

    WHEEL_LAYOUT.forEach((wheel, i) => {
      this.controller.setWheelEngineForce(i, engineForce);
      this.controller.setWheelBrake(i, brakeForce);
      this.controller.setWheelSteering(i, wheel.steered ? this.steeringAngle : 0);
    });

    this.controller.updateVehicle(dt, undefined, undefined, this.excludeChassis);
  }

  wheelState(index: number): WheelVisualState {
    return {
      steering: this.controller.wheelSteering(index) ?? 0,
      suspensionLength: this.controller.wheelSuspensionLength(index) ?? SUSPENSION_REST_LENGTH,
      rotation: this.controller.wheelRotation(index) ?? 0,
      inContact: this.controller.wheelIsInContact(index),
    };
  }
}
