import RAPIER from "@dimforge/rapier3d-compat";
import { maxSteerAngle, type DriveInput } from "../vehicles/raycastVehicle";

/**
 * Classical autonomous-driving stack (no ML):
 *
 *   Perception  — forward raycast "lidar" (3 rays) for obstacle braking.
 *   Planning    — Pure Pursuit along the right-lane waypoint loop.
 *   Control     — PI speed control with curvature-based target speed,
 *                 and steering from the Pure Pursuit wheel angle.
 *
 * The output is the same DriveInput the player produces, so manual and
 * autopilot share the entire actuation path (smoothing, Rapier vehicle).
 * An ML driver (imitation learning) can replace this class later without
 * touching the vehicle or input layers.
 *
 * Parking is a small state machine on top of the same primitives:
 * track following -> capped approach speed -> guide points into the aisle
 * -> slow final entry into the slot -> parked. Requesting the track again
 * while parked reverses out to the aisle and resumes waypoint following.
 */
export interface VehiclePose {
  x: number;
  z: number;
  /** Heading angle where forward = (sin(yaw), cos(yaw)) in XZ. */
  yaw: number;
  /** Forward speed in m/s (positive = toward local +Z). */
  speed: number;
}

interface Waypoint {
  x: number;
  z: number;
}

const WHEELBASE = 2.9; // m, matches the RapierVehicle wheel layout
const MAX_SPEED = 16; // m/s on straights
const MIN_SPEED = 4.5; // m/s in the tightest corners
const LATERAL_ACCEL_LIMIT = 4.2; // m/s^2 used to derive cornering speed
// Dense near the centre (0.05 rad steps): at 25 m the beams are ~1.25 m
// apart, narrower than a car cabin (1.56 m), so an offset obstacle cannot
// slip between rays the way it could with the old 4-ray fan.
const SENSOR_RAY_ANGLES = [
  -1.0, -0.75, -0.5, -0.35, -0.25, -0.2, -0.15, -0.1, -0.05, 0,
  0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.7, 0.85,
] as const;

/** One recorded sensor ray for the debug visualisation in main.ts. */
export interface SensorRayDebug {
  ox: number; oy: number; oz: number;
  ex: number; ey: number; ez: number;
  hit: boolean;
  fixed: boolean;
}

interface ObstacleScan {
  /** Distance (ray length from the front bumper) to the closest obstacle in our corridor, if any. */
  ownLaneDist: number | null;
  ownLanePoint: { x: number; z: number } | null;
  /** Closest dynamic hit in the overtaking-lane band (for tracking while alongside). */
  overtakePoint: { x: number; z: number } | null;
  /** No obstacle detected in the overtaking lane corridor (positive lateral side). */
  adjacentClear: boolean;
  /** Closest longitudinal distance of any hit in the adjacent-lane band, if any. */
  adjacentDist: number | null;
  /** Closest fixed-collider (wall/building) hit ahead, Infinity if none. */
  wallDist: number;
  wallLateral: number;
  /** 0..1 brake demand from corridor obstacles inside the stopping distance. */
  brakeDemand: number;
  /** Distance to an obstacle directly behind, if the rear ray hits one. */
  rearDist: number | null;
}

const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, v));
const wrapPi = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

export type AutopilotMode = "track" | "parking" | "parked" | "exiting";

export class Autopilot {
  /** Current target speed in m/s (debug/HUD). */
  targetSpeed = 0;
  mode: AutopilotMode = "track";
  /** Last scan's rays, for visualisation (only filled when recording). */
  readonly debugRays: SensorRayDebug[] = [];
  private recordDebug = false;

  setDebugRecording(on: boolean) {
    this.recordDebug = on;
    if (!on) this.debugRays.length = 0;
  }

  private readonly points: Waypoint[];
  private readonly spacing: number;
  private readonly maxSpeed: number;
  private readonly allowOvertake: boolean;
  private readonly world: RAPIER.World;
  private readonly chassis: RAPIER.RigidBody;
  private readonly slot: Waypoint | null;
  private readonly parkingGuide: Waypoint[];
  private waypointIndex = 0;
  private integral = 0;
  private parkingIntegral = 0;
  private parkingStuckTimer = 0;
  private overtakeStage: "none" | "wait" | "out" | "return" | "backoff" = "none";
  private lateralShift = 0; // metres toward the overtaking lane (local +X side)
  private obstaclePoint: { x: number; z: number } | null = null;
  private obstacleVel = { x: 0, z: 0 };
  private obstacleSpeed = 0; // forward component of obstacleVel
  private backoffStart: { x: number; z: number } | null = null;
  private stuckTimer = 0;
  private adjacentClearTime = 0;
  private overtakeCooldown = 0;
  private parkingStage = 0;
  private exitStage = 0;
  private exitStuckTimer = 0;
  private nudgeStart: { x: number; z: number } | null = null;
  private guideIndex = 0;

  constructor(
    world: RAPIER.World,
    chassis: RAPIER.RigidBody,
    waypoints: ReadonlyArray<Waypoint>,
    parkingSlot?: Waypoint,
    options?: { maxSpeed?: number; allowOvertake?: boolean },
  ) {
    this.world = world;
    this.chassis = chassis;
    this.maxSpeed = options?.maxSpeed ?? MAX_SPEED;
    this.allowOvertake = options?.allowOvertake ?? true;
    this.points = waypoints.map((p) => ({ x: p.x, z: p.z }));
    this.slot = parkingSlot ? { x: parkingSlot.x, z: parkingSlot.z } : null;
    // Guide points from the entrance (east end of the lot) through the aisle
    // to the slot mouth. Slots face south (+Z, nose-in) in this lot. The
    // points follow a 10 m radius left-turn arc (westbound -> southbound)
    // ending on the slot centreline, so the car arrives aligned with the
    // slot instead of diagonal, with a straight run left to settle.
    this.parkingGuide = parkingSlot
      ? [
          { x: parkingSlot.x + 10, z: 56 },
          { x: parkingSlot.x + 5, z: 57.3 },
          { x: parkingSlot.x + 1.3, z: 61 },
          { x: parkingSlot.x, z: 66 },
        ]
      : [];

    // Average waypoint spacing (the track builder resamples every ~5 m).
    let total = 0;
    for (let i = 0; i < this.points.length; i++) {
      const a = this.points[i];
      const b = this.points[(i + 1) % this.points.length];
      total += Math.hypot(b.x - a.x, b.z - a.z);
    }
    this.spacing = total / this.points.length;
  }

  /** Re-acquire the nearest waypoint (call when autopilot is switched on). */
  reset(pose: VehiclePose) {
    this.mode = "track";
    this.parkingStage = 0;
    this.waypointIndex = this.nearestIndex(pose, 0, this.points.length);
    this.integral = 0;
    this.parkingIntegral = 0;
    this.overtakeStage = "none";
    this.lateralShift = 0;
    this.obstaclePoint = null;
    this.obstacleVel = { x: 0, z: 0 };
    this.obstacleSpeed = 0;
    this.backoffStart = null;
    this.stuckTimer = 0;
    this.adjacentClearTime = 0;
    this.overtakeCooldown = 0;
  }

  /** Indicators the driver would show now: left = toward local +X (overtake /
   * parking turn-in), right = toward local -X (returning / exiting arc). */
  signalSide(): "left" | "right" | "off" {
    if (this.mode === "parking") return this.parkingStage >= 1 ? "left" : "off";
    if (this.mode === "exiting") return this.exitStage >= 1 ? "right" : "off";
    if (this.mode !== "track") return "off";
    if (this.overtakeStage === "out") return "left";
    if (this.overtakeStage === "return") return "right";
    return "off";
  }

  /** Start parking (or cancel back to track driving / exit when parked). */
  toggleParking(pose: VehiclePose) {
    if (!this.slot) return;
    if (this.mode === "parked" || this.mode === "parking" || this.mode === "exiting") {
      this.requestTrack(pose);
      return;
    }
    this.mode = "parking";
    this.parkingStage = 0;
    this.guideIndex = 0;
    this.parkingIntegral = 0;
    this.overtakeStage = "none";
    this.lateralShift = 0;
    this.waypointIndex = this.nearestIndex(pose, 0, this.points.length);
  }

  /** Resume track driving; reverses out of the slot first when parked. */
  requestTrack(pose: VehiclePose) {
    if (this.mode === "parked") {
      this.mode = "exiting";
      this.exitStage = 0;
      this.exitStuckTimer = 0;
      this.nudgeStart = null;
      this.parkingIntegral = 0;
      return;
    }
    this.reset(pose);
  }

  compute(pose: VehiclePose, dt: number): DriveInput {
    if (this.mode === "parked") {
      this.targetSpeed = 0;
      return { throttle: 0, brake: 1, steer: 0 };
    }
    if (this.mode === "exiting") return this.computeExit(pose, dt);
    if (this.mode === "parking") return this.computeParking(pose, dt);
    return this.computeTrack(pose, dt);
  }

  private computeTrack(pose: VehiclePose, dt: number): DriveInput {
    const count = this.points.length;

    // --- Planning: nearest waypoint in a window around the last one,
    // with a global re-acquisition if the car has wandered far away.
    let nearest = this.nearestIndex(pose, this.waypointIndex - 2, 44);
    if (this.distanceTo(nearest, pose) > 30) {
      nearest = this.nearestIndex(pose, 0, count);
    }
    this.waypointIndex = nearest;

    const scan = this.scanObstacles(pose);
    const curvature = this.curvatureAhead(nearest);

    // Pure Pursuit lookahead grows with speed.
    const lookahead = clamp(4.5 + pose.speed * 0.55, 4.5, 13);
    const targetFloatIndex = nearest + lookahead / this.spacing;
    const laneTarget = this.pointAtFloatIndex(targetFloatIndex);
    // Shift along the PATH tangent AT THE TARGET point. Using the nearest
    // waypoint's tangent (or the car heading) rotates the shifted target
    // on curves and can put it beyond the barrier — the car then drives
    // into the wall mid-overtake on hairpins.
    const tgtA = this.pointAtFloatIndex(targetFloatIndex - 1);
    const tgtB = this.pointAtFloatIndex(targetFloatIndex + 1);
    const tgtLen = Math.max(Math.hypot(tgtB.x - tgtA.x, tgtB.z - tgtA.z), 0.001);
    const shiftDirX = (tgtB.z - tgtA.z) / tgtLen;
    const shiftDirZ = -(tgtB.x - tgtA.x) / tgtLen;
    const nearestPoint = this.points[nearest];
    // Lateral offset of the detected own-lane obstacle from OUR lane
    // centreline (lane-relative, not heading-frame): on curves the
    // heading-frame lateral of an adjacent-lane car shrinks below the
    // corridor threshold and gets misclassified as blocking our lane.
    const ownLaneLat = scan.ownLanePoint
      ? this.laneLateralOf(scan.ownLanePoint, nearest)
      : null;
    const ownLaneValid = ownLaneLat === null || Math.abs(ownLaneLat) <= 3.2;

    // Overtake planning: update the lane-change state, then shift the
    // Pure Pursuit target sideways by the current lateral shift (toward
    // local +X, the adjacent lane) while passing.
    const cruiseSpeed = clamp(
      curvature > 1e-4
        ? Math.min(this.maxSpeed, Math.sqrt(LATERAL_ACCEL_LIMIT / curvature))
        : this.maxSpeed,
      MIN_SPEED,
      this.maxSpeed,
    );
    this.updateOvertakeState(pose, scan, dt, curvature, cruiseSpeed, nearest);

    const target = {
      x: laneTarget.x + shiftDirX * this.lateralShift,
      z: laneTarget.z + shiftDirZ * this.lateralShift,
    };
    // Actual lateral offset from the lane centreline (vs the target shift).
    const actualLat = (pose.x - nearestPoint.x) * shiftDirX + (pose.z - nearestPoint.z) * shiftDirZ;
    const dx = target.x - pose.x;
    const dz = target.z - pose.z;
    const targetDist = Math.max(Math.hypot(dx, dz), 0.001);
    const headingError = wrapPi(Math.atan2(dx, dz) - pose.yaw);
    const desiredWheelAngle = Math.atan2(2 * WHEELBASE * Math.sin(headingError), targetDist);
    let steer = clamp(desiredWheelAngle / maxSteerAngle(pose.speed), -1, 1);

    // --- Speed: slow down for the curvature ahead and for large heading errors.
    let targetSpeed = this.maxSpeed;
    if (curvature > 1e-4) {
      targetSpeed = Math.min(targetSpeed, Math.sqrt(LATERAL_ACCEL_LIMIT / curvature));
    }
    if (Math.abs(headingError) > 0.5) {
      targetSpeed = Math.min(targetSpeed, 6);
    }
    targetSpeed = clamp(targetSpeed, MIN_SPEED, this.maxSpeed);

    // Adaptive following for vehicles that never overtake (oncoming lane):
    // match the gap gradually from long range instead of only emergency-
    // braking inside the stopping distance.
    if (!this.allowOvertake && scan.ownLaneDist !== null && ownLaneValid) {
      const desiredGap = 5.0 + Math.max(0, this.obstacleSpeed) * 0.55;
      targetSpeed = Math.min(
        targetSpeed,
        clamp(this.obstacleSpeed + (scan.ownLaneDist - desiredGap) * 0.45, 0, this.maxSpeed),
      );
    }

    // Overtake speed policy: creep to a polite stop behind the obstacle,
    // accelerate past once the lane change is underway, then settle back.
    if (this.overtakeStage === "wait") {
      // Follow at a speed-dependent safe gap behind the (possibly moving)
      // obstacle: gap grows with its speed, and we only creep to a stop
      // for a stationary obstacle.
      const waitDist =
        scan.ownLaneDist ??
        (this.obstaclePoint
          ? Math.hypot(this.obstaclePoint.x - pose.x, this.obstaclePoint.z - pose.z) - 2.2
          : null);
      const desiredGap = (this.obstacleSpeed < 1 ? 7.5 : 5.0) + Math.max(0, this.obstacleSpeed) * 0.55;
      targetSpeed =
        waitDist !== null
          ? clamp(Math.max(0, this.obstacleSpeed) + (waitDist - desiredGap) * 0.45, 0, this.maxSpeed)
          : 0;
    } else if (this.overtakeStage === "backoff") {
      targetSpeed = -2;
    } else if (this.overtakeStage === "out") {
      // Match the obstacle's speed (+ margin) while shifting, then pull
      // ahead at pass speed. Rolling lane changes keep a brisk 7 m/s;
      // creep at 2.2 only when starting from near-standstill close behind
      // a stationary obstacle, where the turn needs the extra room.
      const passSpeed = Math.min(
        clamp(this.obstacleSpeed + 4, 7, this.maxSpeed),
        Math.max(cruiseSpeed, this.obstacleSpeed + 1.5),
      );
      const closeBehind = scan.ownLaneDist !== null && scan.ownLaneDist < 10;
      targetSpeed =
        this.obstacleSpeed < 1 && actualLat < 3 && closeBehind
          ? 2.2
          : this.lateralShift > 5.5
            ? passSpeed
            : clamp(this.obstacleSpeed + 2.5, 7, passSpeed);
    } else if (this.overtakeStage === "return") {
      // Returning behind the obstacle: match its gap/speed instead of
      // accelerating back toward it. Only pull ahead once clear of it.
      if (scan.ownLaneDist !== null) {
        const desiredGap = (this.obstacleSpeed < 1 ? 7.5 : 5.0) + Math.max(0, this.obstacleSpeed) * 0.55;
        targetSpeed = clamp(
          this.obstacleSpeed + (scan.ownLaneDist - desiredGap) * 0.45,
          0,
          this.maxSpeed,
        );
      } else {
        targetSpeed = Math.min(
          clamp(this.obstacleSpeed + 4, 7, this.maxSpeed),
          Math.max(cruiseSpeed, this.obstacleSpeed + 1.5),
        );
      }
    }
    this.targetSpeed = targetSpeed;

    const error = targetSpeed - pose.speed;
    this.integral = clamp(this.integral + error * dt, -30, 30);
    let throttle = clamp(0.22 * error + 0.015 * this.integral, -1, 1);
    let brake = error < -0.4 ? clamp(-error * 0.18, 0, 1) : 0;
    if (brake > 0) throttle = Math.min(throttle, 0);

    // --- Perception: brake for corridor obstacles while following or
    // waiting; while overtaking, the lane change itself is the avoidance.
    const sensorBrake =
      !ownLaneValid ||
      this.overtakeStage === "out" ||
      this.overtakeStage === "return" ||
      this.overtakeStage === "backoff"
        ? 0
        : scan.brakeDemand;
    if (sensorBrake > 0) {
      brake = Math.max(brake, sensorBrake);
      throttle = Math.min(throttle, 0);
    }
    // Hard hold while waiting close behind an obstacle: never creep into it.
    if (
      this.overtakeStage === "wait" &&
      scan.ownLaneDist !== null &&
      scan.ownLaneDist < 2.2
    ) {
      brake = 1;
      throttle = Math.min(throttle, 0);
    }

    // --- Wall avoidance: a fixed collider (barrier/building) very close
    // ahead in the corridor — brake and steer away from its side.
    if (scan.wallDist < 4.5) {
      brake = Math.max(brake, 0.65);
      throttle = Math.min(throttle, 0);
      steer = clamp(steer - Math.sign(scan.wallLateral) * 0.85, -1, 1);
    }

    // Reversing out of a wedged position: keep the wheel straight.
    if (this.overtakeStage === "backoff") steer = 0;

    return { throttle, brake, steer };
  }

  /** PI speed control for parking stages (separate integral from tracking). */
  private parkingSpeedControl(pose: VehiclePose, targetSpeed: number, dt: number) {
    const error = targetSpeed - pose.speed;
    this.parkingIntegral = clamp(this.parkingIntegral + error * dt, -15, 15);
    let throttle = clamp(0.3 * error + 0.02 * this.parkingIntegral, -1, 1);
    // Brake only against the direction of travel: too fast forward needs
    // brake when error < 0; too fast in reverse when error > 0.
    let brake = 0;
    if (targetSpeed >= 0 && error < -0.3) brake = clamp(-error * 0.25, 0, 1);
    if (targetSpeed < 0 && error > 0.3) brake = clamp(error * 0.25, 0, 1);
    if (brake > 0) throttle = targetSpeed >= 0 ? Math.min(throttle, 0) : Math.max(throttle, 0);
    return { throttle, brake };
  }

  /** Pure-pursuit style drive toward a point at a capped speed. */
  private driveToward(pose: VehiclePose, target: Waypoint, targetSpeed: number, dt: number): DriveInput {
    const dx = target.x - pose.x;
    const dz = target.z - pose.z;
    const dist = Math.max(Math.hypot(dx, dz), 0.001);
    const headingError = wrapPi(Math.atan2(dx, dz) - pose.yaw);
    const lookahead = Math.max(dist, 2 + Math.abs(pose.speed) * 0.4);
    const desiredWheelAngle = Math.atan2(2 * WHEELBASE * Math.sin(headingError), lookahead);
    const steer = clamp(desiredWheelAngle / maxSteerAngle(pose.speed), -1, 1);

    const { throttle, brake } = this.parkingSpeedControl(pose, targetSpeed, dt);
    const sensorBrake = this.obstacleBrake(pose);
    return {
      throttle: sensorBrake > 0 ? Math.min(throttle, 0) : throttle,
      brake: Math.max(brake, sensorBrake),
      steer,
    };
  }

  private computeParking(pose: VehiclePose, dt: number): DriveInput {
    const slot = this.slot;
    if (!slot) {
      this.mode = "track";
      return this.computeTrack(pose, dt);
    }

    if (this.parkingStage === 0) {
      // Follow the track, but cap speed on the bottom straight near the lot
      // so the turn-in is taken slowly.
      const input = this.computeTrack(pose, dt);
      const nearLot = pose.x <= slot.x + 35 && pose.z > 35 && pose.z < 62;
      if (nearLot) {
        const capped = this.parkingSpeedControl(pose, 6, dt);
        input.throttle = capped.throttle;
        input.brake = Math.max(input.brake, capped.brake);
      }
      if (pose.x <= slot.x + 17 && pose.z > 40 && pose.z < 60) {
        this.parkingStage = 1;
        this.guideIndex = 0;
        this.parkingIntegral = 0;
        this.parkingStuckTimer = 0;
      }
      return input;
    }

    if (this.parkingStage === 1) {
      const parkingScan = this.scanObstacles(pose);
      // Deadlock recovery: stopped in/near the adjacent lane face-to-face
      // with oncoming traffic — reverse back out of the lane and retry
      // the turn-in once it has passed.
      if (
        pose.z >= 54 &&
        Math.abs(pose.speed) < 0.8 &&
        parkingScan.ownLaneDist !== null &&
        parkingScan.ownLaneDist < 6
      ) {
        this.parkingStuckTimer += dt;
        if (this.parkingStuckTimer > 2) {
          this.parkingStage = 3;
          this.parkingStuckTimer = 0;
          this.parkingIntegral = 0;
        }
      } else {
        this.parkingStuckTimer = 0;
      }
      if (this.parkingStage === 3) {
        this.targetSpeed = -1.5;
        if (pose.z <= 52) {
          this.parkingStage = 0;
          this.parkingIntegral = 0;
          return { throttle: 0, brake: 1, steer: 0 };
        }
        const { throttle, brake } = this.parkingSpeedControl(pose, -1.5, dt);
        return { throttle, brake, steer: 0 };
      }
      // Crossing into the adjacent lane: hold position while oncoming
      // traffic approaches in it, but only while still north of the lane
      // (z<56); once committed, continue through instead of stopping in it.
      // Primary check is a world-space ray along the oncoming lane (centre
      // z = slot.z-18.1 on this lot's straight): player-frame bands miss
      // the oncoming car once the heading has rotated during turn-in.
      const laneZ = slot.z - 18.1;
      const laneRay = new RAPIER.Ray(
        { x: pose.x - 28, y: 1.0, z: laneZ },
        { x: 1, y: 0, z: 0 },
      );
      const laneHit = this.world.castRay(
        laneRay,
        28,
        true,
        undefined,
        undefined,
        undefined,
        this.chassis,
      );
      const oncomingInLane =
        laneHit !== null &&
        laneHit.collider.parent()?.bodyType() === RAPIER.RigidBodyType.Dynamic &&
        pose.x - 28 + laneHit.timeOfImpact < pose.x + 2;
      if (
        pose.z < 56 &&
        (oncomingInLane ||
          (parkingScan.adjacentDist !== null &&
            parkingScan.adjacentDist > -6 &&
            parkingScan.adjacentDist < 25))
      ) {
        this.targetSpeed = 0;
        return { throttle: 0, brake: 1, steer: 0 };
      }
      const guide = this.parkingGuide[Math.min(this.guideIndex, this.parkingGuide.length - 1)];
      const input = this.driveToward(pose, guide, 3.4, dt);
      const dist = Math.hypot(guide.x - pose.x, guide.z - pose.z);
      if (dist < 3.2) {
        this.guideIndex++;
        if (this.guideIndex >= this.parkingGuide.length) {
          this.parkingStage = 2;
          this.parkingIntegral = 0;
        }
      }
      return input;
    }

    // Final entry: creep nose-in to the slot centre (heading south, yaw 0),
    // slowing as the centre approaches, then hold parked.
    const distToSlot = Math.hypot(slot.x - pose.x, slot.z - pose.z);
    const targetSpeed = clamp(distToSlot * 0.4, 0.3, 2.0);
    this.targetSpeed = targetSpeed;

    const forwardX = Math.sin(pose.yaw);
    const forwardZ = Math.cos(pose.yaw);
    // >0 when the car has passed the slot centre along its heading.
    const along = (pose.x - slot.x) * forwardX + (pose.z - slot.z) * forwardZ;
    const yawErr = Math.abs(wrapPi(pose.yaw));
    const slowEnough = Math.abs(pose.speed) < 0.9;
    // Also require being near the slot centreline laterally: stopping
    // offset toward a neighbour leaves no room for the reverse exit arc
    // (it wedges against the neighbouring parked car).
    const lateralOff = Math.abs(pose.x - slot.x);
    if (
      (distToSlot < 0.95 && lateralOff < 0.3 && yawErr < 0.25 && slowEnough) ||
      (along > 0.4 && along < 1.2 && lateralOff < 0.45 && distToSlot < 2.0 && yawErr < 0.3 && slowEnough)
    ) {
      this.mode = "parked";
      this.targetSpeed = 0;
      return { throttle: 0, brake: 1, steer: 0 };
    }
    // Overshot the centre: reverse back until it is ahead again instead of
    // trying to U-turn inside the slot.
    if (along > 0.3 && distToSlot < 2.5 && yawErr < 0.4) {
      return { throttle: -0.4, brake: 0, steer: 0 };
    }
    return this.driveToward(pose, slot, targetSpeed, dt);
  }

  private computeExit(pose: VehiclePose, dt: number): DriveInput {
    const slot = this.slot;
    if (!slot) {
      this.mode = "track";
      return this.computeTrack(pose, dt);
    }

    if (this.exitStage === 0) {
      // Phase A: straighten the heading to south (yaw 0) while reversing
      // straight north out of the slot row. Rotating the nose west INSIDE
      // the slot is geometrically impossible (the rotated footprint,
      // ~3.1 m, is wider than the 2.9 m slot): the front corner sweeps
      // into the neighbouring parked car and the car wedges. Straight
      // reverse with yaw correction only needs the car's own width.
      // In reverse, a positive wheel angle yaws the car negatively.
      this.targetSpeed = -1.6;
      const yawErr = wrapPi(-pose.yaw);
      const maxSteer = maxSteerAngle(pose.speed);
      const desiredWheelAngle = clamp(-yawErr * 1.6, -maxSteer, maxSteer);
      const steer = clamp(desiredWheelAngle / maxSteer, -1, 1);
      let { throttle, brake } = this.parkingSpeedControl(pose, -1.6, dt);
      // Rear ray safety: stop reversing if something is right behind.
      const rearScan = this.scanObstacles(pose);
      if (rearScan.rearDist !== null && rearScan.rearDist < 1.5) {
        throttle = 0;
        brake = 1;
      }

      // Wedge detection: commanded reverse but the car is not moving
      // (e.g. backed into the neighbouring parked car because the parked
      // pose was offset toward it). Recover with a forward nudge (below).
      if (Math.abs(pose.speed) < 0.3 && throttle < -0.3) {
        this.exitStuckTimer += dt;
        if (this.exitStuckTimer > 1.2) {
          this.exitStage = 2;
          this.nudgeStart = { x: pose.x, z: pose.z };
          this.exitStuckTimer = 0;
        }
      } else {
        this.exitStuckTimer = 0;
      }

      if (this.exitStage === 0) {
        if (pose.z <= slot.z - 5) {
          this.exitStage = 1;
          this.parkingIntegral = 0;
        }
        return { throttle, brake, steer };
      }
    }

    if (this.exitStage === 2) {
      // Forward nudge away from the wedging neighbour (steer toward local
      // +X, i.e. east when facing south), then retry the reverse arc.
      const traveled = this.nudgeStart
        ? Math.hypot(pose.x - this.nudgeStart.x, pose.z - this.nudgeStart.z)
        : 99;
      if (traveled > 2.2 || pose.z > slot.z + 1.2) {
        this.exitStage = 0;
        this.parkingIntegral = 0;
        this.targetSpeed = 0;
        return { throttle: 0, brake: 1, steer: 0 };
      }
      this.targetSpeed = 1.0;
      const { throttle, brake } = this.parkingSpeedControl(pose, 1.0, dt);
      // Steer west (negative): rotating the nose west swings the rear-west
      // corner east, away from a wedging neighbour on that side, while the
      // car advances south-west clear of the parked row's rear face.
      return { throttle, brake, steer: -0.8 };
    }

    if (this.exitStage === 1) {
      // Phase B: clear of the parked row, swing the nose from south to
      // west over the next 6 m of reversing, finishing inside the lot
      // throat (z >= slot.z-13) — never backing into the road lanes,
      // where oncoming traffic drives.
      this.targetSpeed = -1.8;
      const progress = clamp((slot.z - 5 - pose.z) / 6, 0, 1);
      const desiredYaw = -progress * (Math.PI / 2);
      const yawErr = wrapPi(desiredYaw - pose.yaw);
      const maxSteer = maxSteerAngle(pose.speed);
      const desiredWheelAngle = clamp(-yawErr * 1.6, -maxSteer, maxSteer);
      const steer = clamp(desiredWheelAngle / maxSteer, -1, 1);
      let { throttle, brake } = this.parkingSpeedControl(pose, -1.8, dt);
      const rearScan = this.scanObstacles(pose);
      if (rearScan.rearDist !== null && rearScan.rearDist < 1.5) {
        throttle = 0;
        brake = 1;
      }
      const headingWest = Math.abs(wrapPi(pose.yaw + Math.PI / 2)) < 0.4;
      if ((pose.z <= slot.z - 11 && headingWest) || pose.z <= slot.z - 13) {
        this.exitStage = 3;
        this.parkingIntegral = 0;
      }
      return { throttle, brake, steer };
    }

    // Drive west along the aisle (already facing west), then hand back to
    // track following, which merges north onto the bottom straight.
    const exitTarget = { x: slot.x - 14, z: 63 };
    this.targetSpeed = 3.2;
    const input = this.driveToward(pose, exitTarget, 3.2, dt);
    const dist = Math.hypot(exitTarget.x - pose.x, exitTarget.z - pose.z);
    if (dist < 3 || pose.x < slot.x - 13) {
      this.reset(pose);
    }
    return input;
  }

  private distanceTo(index: number, pose: VehiclePose): number {
    const p = this.points[index];
    return Math.hypot(p.x - pose.x, p.z - pose.z);
  }

  private nearestIndex(pose: VehiclePose, start: number, windowSize: number): number {
    const count = this.points.length;
    let best = start;
    let bestDist = Infinity;
    for (let k = 0; k < windowSize; k++) {
      const i = ((Math.round(start) + k) % count + count) % count;
      const d = this.distanceTo(i, pose);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    return best;
  }

  private pointAtFloatIndex(floatIndex: number): Waypoint {
    const count = this.points.length;
    const wrapped = ((floatIndex % count) + count) % count;
    const i = Math.floor(wrapped);
    const frac = wrapped - i;
    const a = this.points[i];
    const b = this.points[(i + 1) % count];
    return { x: a.x + (b.x - a.x) * frac, z: a.z + (b.z - a.z) * frac };
  }

  /** Path curvature (1/m) a few metres ahead, from three sampled points. */
  private curvatureAhead(nearest: number): number {
    const a = this.pointAtFloatIndex(nearest + 6 / this.spacing);
    const b = this.pointAtFloatIndex(nearest + 14 / this.spacing);
    const c = this.pointAtFloatIndex(nearest + 22 / this.spacing);
    const ab = Math.hypot(b.x - a.x, b.z - a.z);
    const bc = Math.hypot(c.x - b.x, c.z - b.z);
    const ca = Math.hypot(a.x - c.x, a.z - c.z);
    const area2 = Math.abs((b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z));
    if (area2 < 1e-6 || ab === 0 || bc === 0 || ca === 0) return 0;
    const radius = (ab * bc * ca) / (2 * area2);
    return radius > 0 ? 1 / radius : 0;
  }

  private stopDistance(speed: number): number {
    const speedAbs = Math.abs(speed);
    return 3 + speedAbs * 0.6 + (speedAbs * speedAbs) / 12;
  }

  /**
   * Cast the forward sensor rays and classify hits in the vehicle frame:
   * obstacles in our corridor, anything in the overtaking lane (positive
   * lateral side), and close fixed colliders (walls/buildings).
   */
  private scanObstacles(pose: VehiclePose): ObstacleScan {
    const stopDist = this.stopDistance(pose.speed);
    // Long cast range so oncoming traffic in the adjacent lane is seen in
    // time to abort an overtake (closing speeds can exceed 15 m/s).
    const castDist = Math.max(stopDist + 14, 34);
    const forwardX = Math.sin(pose.yaw);
    const forwardZ = Math.cos(pose.yaw);
    const rightX = Math.cos(pose.yaw);
    const rightZ = -Math.sin(pose.yaw);
    const origin = {
      x: pose.x + forwardX * 2.2,
      y: 1.0,
      z: pose.z + forwardZ * 2.2,
    };

    let ownLaneDist = Infinity;
    let ownLanePoint: { x: number; z: number } | null = null;
    let adjacentClear = true;
    let adjacentDist = Infinity;
    let wallDist = Infinity;
    let wallLateral = 0;
    let brakeDemand = 0;
    let rearDist: number | null = null;
    let overtakePoint: { x: number; z: number } | null = null;
    let overtakeDist = Infinity;

    // Forward fan from the front bumper, two side rays from the centre
    // (alongside traffic), and one rear ray for reversing stages.
    const rays: Array<{ ox: number; oy: number; oz: number; heading: number; cast: number; rear: boolean }> = [];
    for (const offset of SENSOR_RAY_ANGLES) {
      rays.push({ ox: origin.x, oy: origin.y, oz: origin.z, heading: pose.yaw + offset, cast: castDist, rear: false });
    }
    // Side rays at y=0.85 (chassis height): at y=1.0 they would thread
    // between the neighbouring car's chassis top (~0.91) and its cabin.
    rays.push({ ox: pose.x, oy: 0.85, oz: pose.z, heading: pose.yaw + Math.PI / 2, cast: 9, rear: false });
    rays.push({ ox: pose.x, oy: 0.85, oz: pose.z, heading: pose.yaw - Math.PI / 2, cast: 9, rear: false });
    rays.push({
      ox: pose.x - forwardX * 2.2,
      oy: 1.0,
      oz: pose.z - forwardZ * 2.2,
      heading: pose.yaw + Math.PI,
      cast: 6,
      rear: true,
    });
    if (this.recordDebug) this.debugRays.length = 0;

    for (const r of rays) {
      const dirX = Math.sin(r.heading);
      const dirZ = Math.cos(r.heading);
      const ray = new RAPIER.Ray({ x: r.ox, y: r.oy, z: r.oz }, { x: dirX, y: 0, z: dirZ });
      const hit = this.world.castRay(
        ray,
        r.cast,
        true,
        undefined,
        undefined,
        undefined,
        this.chassis,
      );

      const hitLen = hit ? hit.timeOfImpact : r.cast;
      const isFixed = hit
        ? hit.collider.parent()?.bodyType() === RAPIER.RigidBodyType.Fixed
        : false;
      if (this.recordDebug) {
        this.debugRays.push({
          ox: r.ox, oy: r.oy, oz: r.oz,
          ex: r.ox + dirX * hitLen, ey: r.oy, ez: r.oz + dirZ * hitLen,
          hit: !!hit,
          fixed: isFixed,
        });
      }
      if (!hit) continue;
      if (r.rear) {
        rearDist = hit.timeOfImpact;
        continue;
      }

      const hitX = r.ox + dirX * hit.timeOfImpact;
      const hitZ = r.oz + dirZ * hit.timeOfImpact;
      const relX = hitX - pose.x;
      const relZ = hitZ - pose.z;
      const longitudinal = relX * forwardX + relZ * forwardZ;
      const lateral = relX * rightX + relZ * rightZ;

      // Only count fixed hits AHEAD of the centre: a parked neighbour
      // alongside (longitudinal ~0) must not trap the car with permanent
      // wall-avoidance braking.
      if (isFixed && longitudinal > 0.5 && Math.abs(lateral) <= 3.2 && hit.timeOfImpact < wallDist) {
        wallDist = hit.timeOfImpact;
        wallLateral = lateral;
      }

      // Corridor obstacles for braking/overtaking are dynamic bodies (cars).
      // Fixed hits feed wall avoidance only, so curved barriers ahead do not
      // cause false braking while following the lane. Vehicles that never
      // overtake (oncoming lane) use a wider corridor so they start braking
      // gradually as soon as someone encroaches, not as an emergency stop.
      const corridorHalf = this.allowOvertake ? 2.3 : 3.2;
      if (!isFixed && Math.abs(lateral) <= corridorHalf && longitudinal > -1) {
        if (hit.timeOfImpact < ownLaneDist) {
          ownLaneDist = hit.timeOfImpact;
          ownLanePoint = { x: hitX, z: hitZ };
        }
        if (hit.timeOfImpact < stopDist) {
          const severity = 1 - hit.timeOfImpact / stopDist;
          brakeDemand = Math.max(brakeDemand, 0.35 + 0.65 * severity);
        }
      }

      if (!isFixed && lateral > 2.3 && lateral < 10 && longitudinal > -6 && hit.timeOfImpact < overtakeDist) {
        overtakeDist = hit.timeOfImpact;
        overtakePoint = { x: hitX, z: hitZ };
      }

      // Adjacent lane corridor (positive lateral side). The band starts at
      // 3.0 m so a diagonal ray grazing the corner of the own-lane obstacle
      // itself does not falsely report the next lane as blocked; hits very
      // close to the own-lane obstacle point are also ignored.
      const nearOwnObstacle =
        ownLanePoint !== null && Math.hypot(hitX - ownLanePoint.x, hitZ - ownLanePoint.z) < 1.6;
      // Dynamic hits only: the barrier along the adjacent lane is normal
      // road furniture, not a reason to block an overtake forever.
      if (!isFixed && !nearOwnObstacle && lateral > 3.0 && lateral < 10 && longitudinal > -6 && longitudinal < 34) {
        adjacentClear = false;
        adjacentDist = Math.min(adjacentDist, longitudinal);
      }
    }

    return {
      ownLaneDist: ownLaneDist === Infinity ? null : ownLaneDist,
      ownLanePoint,
      overtakePoint,
      adjacentClear,
      adjacentDist: adjacentDist === Infinity ? null : adjacentDist,
      wallDist,
      wallLateral,
      brakeDemand,
      rearDist,
    };
  }

  /** 0..1 brake demand for corridor obstacles (used by parking stages). */
  private obstacleBrake(pose: VehiclePose): number {
    return this.scanObstacles(pose).brakeDemand;
  }

  /**
   * Overtake state machine: none -> wait (stop politely behind the obstacle
   * until the adjacent lane is clear) -> out (shift a lane over and pass) ->
   * return (shift back once the obstacle is behind).
   */
  /**
   * Signed lateral offset of a point from our lane centreline, measured at
   * the point's OWN nearest station (window around the car's nearest index).
   * Measuring at the car's station with the car's heading frame misreads
   * adjacent-lane cars on curves, whose lateral shrinks in heading frame.
   */
  private laneLateralOf(p: { x: number; z: number }, aroundIndex: number): number {
    const count = this.points.length;
    let best = aroundIndex;
    let bestD = Infinity;
    for (let k = -5; k < 45; k++) {
      const i = (((aroundIndex + k) % count) + count) % count;
      const d = Math.hypot(p.x - this.points[i].x, p.z - this.points[i].z);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    const a = this.points[(best - 1 + count) % count];
    const b = this.points[(best + 1) % count];
    const tx = b.x - a.x;
    const tz = b.z - a.z;
    const len = Math.max(Math.hypot(tx, tz), 0.001);
    return (p.x - this.points[best].x) * (tz / len) + (p.z - this.points[best].z) * (-tx / len);
  }

  private updateOvertakeState(
    pose: VehiclePose,
    scan: ObstacleScan,
    dt: number,
    curvature: number,
    cruiseSpeed: number,
    nearestIndex: number,
  ) {
    const laneLatOf = (p: { x: number; z: number }) => this.laneLateralOf(p, nearestIndex);
    // --- Obstacle tracking: refresh the tracked point from fresh hits and
    // estimate its velocity; predict it forward while it is out of view.
    // This is what makes overtaking a MOVING car work: pass detection and
    // pass speed use the predicted current position, not a stale hit.
    // The overtaking-lane point is only used while already passing; in
    // follow/wait stages the tracked obstacle stays the own-lane one, so
    // an oncoming car crossing the fan cannot corrupt the velocity estimate
    // (which previously caused phantom braking).
    // Only accept the corridor hit as our obstacle if it really is in our
    // lane (lane-relative lateral <= 3 m). On curves the heading-frame
    // lateral of an adjacent-lane (oncoming) car can shrink below the
    // corridor threshold and get misclassified as blocking us.
    const ownHit =
      scan.ownLanePoint && Math.abs(laneLatOf(scan.ownLanePoint)) <= 3.0
        ? scan.ownLanePoint
        : null;
    const hitPoint =
      ownHit ??
      (this.overtakeStage === "out" || this.overtakeStage === "return" ? scan.overtakePoint : null);
    if (hitPoint) {
      if (this.obstaclePoint && dt > 0) {
        const predX = this.obstaclePoint.x + this.obstacleVel.x * dt;
        const predZ = this.obstaclePoint.z + this.obstacleVel.z * dt;
        const jump = Math.hypot(hitPoint.x - predX, hitPoint.z - predZ);
        if (jump < 1.5) {
          let instVx = (hitPoint.x - this.obstaclePoint.x) / dt;
          let instVz = (hitPoint.z - this.obstaclePoint.z) / dt;
          const instSpeed = Math.hypot(instVx, instVz);
          if (instSpeed > 20) {
            instVx = (instVx / instSpeed) * 20;
            instVz = (instVz / instSpeed) * 20;
          }
          this.obstacleVel.x += (instVx - this.obstacleVel.x) * 0.08;
          this.obstacleVel.z += (instVz - this.obstacleVel.z) * 0.08;
        } else {
          // Surface switch / new obstacle: reacquire without a velocity spike.
          this.obstacleVel = { x: 0, z: 0 };
        }
      }
      this.obstaclePoint = { x: hitPoint.x, z: hitPoint.z };
    } else if (this.obstaclePoint) {
      this.obstaclePoint.x += this.obstacleVel.x * dt;
      this.obstaclePoint.z += this.obstacleVel.z * dt;
    }
    this.obstacleSpeed = clamp(
      this.obstacleVel.x * Math.sin(pose.yaw) + this.obstacleVel.z * Math.cos(pose.yaw),
      -5,
      25,
    );
    const effDist =
      scan.ownLaneDist ??
      (this.obstaclePoint
        ? Math.hypot(this.obstaclePoint.x - pose.x, this.obstaclePoint.z - pose.z) - 2.2
        : null);

    if (scan.adjacentClear) this.adjacentClearTime += dt;
    else this.adjacentClearTime = 0;
    this.overtakeCooldown = Math.max(0, this.overtakeCooldown - dt);

    // Oncoming-traffic cars never overtake: they just follow their lane and
    // brake (via the corridor brake demand in computeTrack) if someone
    // enters it head-on.
    if (!this.allowOvertake) {
      this.overtakeStage = "none";
      this.lateralShift += clamp(0 - this.lateralShift, -2 * dt, 2 * dt);
      return;
    }

    // Tracked "obstacle" is actually in the adjacent lane (misclassified
    // oncoming traffic): drop it and cancel any overtake instead of
    // braking/shifting for a car that is not in our lane.
    if (
      this.overtakeStage !== "none" &&
      this.obstaclePoint &&
      Math.abs(laneLatOf(this.obstaclePoint)) > 5.0 &&
      // Only while the obstacle is still ahead: once passed, its
      // lane-relative lateral measured at our station grows with the
      // along-path separation on curves and must not cancel the return.
      (this.obstaclePoint.x - pose.x) * Math.sin(pose.yaw) +
        (this.obstaclePoint.z - pose.z) * Math.cos(pose.yaw) >
        0
    ) {
      this.overtakeStage = "none";
      this.obstaclePoint = null;
      this.obstacleVel = { x: 0, z: 0 };
      this.obstacleSpeed = 0;
    }

    switch (this.overtakeStage) {
      case "none": {
        this.lateralShift += clamp(0 - this.lateralShift, -2 * dt, 2 * dt);
        // Follow politely from the braking zone onwards. (An earlier
        // "proactive overtake on first detection" variant made the car
        // change lanes at spawn distance and wedge behind traffic in the
        // adjacent lane, so overtakes now always start from wait.)
        if (ownHit !== null && scan.ownLaneDist !== null && scan.ownLaneDist < this.stopDistance(pose.speed) + 9) {
          this.overtakeStage = "wait";
          this.obstaclePoint = ownHit;
          this.integral = 0;
        }
        break;
      }
      case "wait": {
        // Go for the lane change as soon as the gap and closing speed allow
        // it to complete in time: either already far enough out (>12 m), or
        // slow in absolute terms, or closing slowly on a moving obstacle.
        // Otherwise keep following at a safe gap until the lane clears.
        const closing = pose.speed - this.obstacleSpeed;
        // Pull out based on TIME to reach the obstacle (~2.2 s of closing),
        // not a fixed distance: stay in lane following until then, then
        // change decisively instead of drifting over from 20+ m out.
        const triggerDist = clamp(Math.max(closing, 0) * 2.2 + 6, 11, 20);
        // Conditional overtaking: don't pull out for a car doing near our
        // natural speed here, and don't start a pass in a sharp bend —
        // unless the car ahead is very slow/stopped, where a slow pass
        // is unavoidable and we creep through.
        const cornerOk = curvature < 0.035 || this.obstacleSpeed < 2;
        const worthOvertaking =
          this.obstacleSpeed < 1 || this.obstacleSpeed < cruiseSpeed - 2.5;
        if (
          scan.adjacentClear &&
          this.adjacentClearTime > 0.7 &&
          this.overtakeCooldown <= 0 &&
          cornerOk &&
          worthOvertaking &&
          effDist !== null &&
          effDist < triggerDist &&
          // Stationary obstacle: only pull out once slow enough to finish
          // the shift before arriving. Moving obstacle: early pull-out is
          // fine when the closing speed is small.
          ((effDist > 12 && this.obstacleSpeed >= 1) || pose.speed < 8 || closing < 4.5)
        ) {
          if (effDist < 6.5 && this.obstacleSpeed < 1) {
            // Too close to turn out cleanly (e.g. re-entering after an
            // aborted overtake): reverse a little to open the gap first.
            this.overtakeStage = "backoff";
            this.backoffStart = { x: pose.x, z: pose.z };
          } else {
            this.overtakeStage = "out";
          }
          this.integral = 0;
        } else if (effDist === null || effDist > 26) {
          this.overtakeStage = "none";
          this.obstaclePoint = null;
          this.obstacleVel = { x: 0, z: 0 };
          this.obstacleSpeed = 0;
        }
        break;
      }
      case "backoff": {
        this.lateralShift += clamp(0 - this.lateralShift, -2 * dt, 2 * dt);
        const reversedDist = this.backoffStart
          ? Math.hypot(pose.x - this.backoffStart.x, pose.z - this.backoffStart.z)
          : 0;
        if ((effDist !== null && effDist > 8) || reversedDist > 6) {
          // Gap regained: back to wait, which decides (curvature/gap guards).
          this.overtakeStage = "wait";
          this.integral = 0;
        }
        break;
      }
      case "out": {
        // Stuck against the obstacle ahead for seconds: reverse out.
        if (Math.abs(pose.speed) < 0.5 && scan.ownLaneDist !== null && scan.ownLaneDist < 2.5) {
          this.stuckTimer += dt;
          if (this.stuckTimer > 2.5) {
            this.overtakeStage = "backoff";
            this.backoffStart = { x: pose.x, z: pose.z };
            this.stuckTimer = 0;
            this.integral = 0;
            break;
          }
        } else {
          this.stuckTimer = 0;
        }
        // Anything detected in the overtaking lane ahead (e.g. oncoming
        // traffic): abort back to our lane immediately.
        if (scan.adjacentDist !== null && scan.adjacentDist > -6 && scan.adjacentDist < 28) {
          this.overtakeStage = "return";
          this.overtakeCooldown = 6; // no immediate re-attempt (weaving guard)
          this.integral = 0;
          break;
        }
        // Wedged against the obstacle: reverse back out to regain a gap.
        if (scan.ownLaneDist !== null && scan.ownLaneDist < 1.0 && Math.abs(pose.speed) < 0.5) {
          this.overtakeStage = "backoff";
          this.backoffStart = { x: pose.x, z: pose.z };
          this.integral = 0;
          break;
        }
        // Exponential approach: brisk initial shift, gentle arrival —
        // no abrupt lateral velocity step (the old constant-rate shift felt stiff).
        this.lateralShift += (7.0 - this.lateralShift) * (1 - Math.exp(-2.4 * dt));
        let relLong = Infinity;
        if (this.obstaclePoint) {
          relLong =
            (this.obstaclePoint.x - pose.x) * Math.sin(pose.yaw) +
            (this.obstaclePoint.z - pose.z) * Math.cos(pose.yaw);
        }
        const passed = relLong < -5;
        // Scan-empty shortcut only once fully shifted and well past the
        // obstacle; otherwise the return would cut back into it.
        if (passed || (scan.ownLaneDist === null && this.lateralShift > 5 && relLong < -2)) {
          this.overtakeStage = "return";
          this.integral = 0;
        }
        break;
      }
      case "return": {
        this.lateralShift += (0 - this.lateralShift) * (1 - Math.exp(-1.4 * dt));
        if (this.lateralShift < 0.5) {
          this.overtakeStage = "none";
          this.lateralShift = 0;
          this.obstaclePoint = null;
          this.obstacleVel = { x: 0, z: 0 };
          this.obstacleSpeed = 0;
          this.integral = 0;
        }
        break;
      }
    }
  }
}
