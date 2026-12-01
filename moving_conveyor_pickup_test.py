"""One-arm moving oval-conveyor pickup test.

Run in the project folder alongside end_effectors.py:
    python moving_conveyor_pickup_precision.py

This tests precision phase-timed interception on a larger, faster visual conveyor and uses a simulated fixed-constraint grasp,
NOT verified two-finger contact. The conveyor keeps moving during robot motion.
"""
import math
import time
import numpy as np
import pybullet as p
import pybullet_data
from end_effectors import create_two_finger_gripper

DT = 1 / 240
END_LINK = 6
JOINT_COUNT = 7
TABLE_Z = 0.35
CUBE_SIZE = 0.10
CUBE_Z = TABLE_Z + CUBE_SIZE / 2
TCP_OFFSET = np.array([0.0, 0.0, 0.105])
DOWN = p.getQuaternionFromEuler([math.pi, 0, 0])
CENTER = np.array([-1.75, 0.0])
RADIUS_X = 0.64
RADIUS_Y = 0.76
ANGULAR_SPEED = 1.10  # rad/s; increase gradually if tracking remains accurate
APPROACH_HEIGHT = 0.18
CONTACT_TOLERANCE = 0.035  # 3.5 cm, report actual error
TRACK_TIME = 0.12
LOWER_TIME = 0.38
LIFT_TIME = 0.85
PICKUP_START_ANGLE = -0.48  # approach the near-side edge from negative Y
PREPOSITION_TIME = 2.5
MAX_JOINT_CHANGE_PER_STEP = 0.055  # suppress IK solution jumps
MAX_VELOCITY = 3.5
MOTOR_FORCE = 300

client = p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(DT)
p.setRealTimeSimulation(0)
p.loadURDF('plane.urdf')

# Conveyor support surface beneath a visibly circulating oval track.
platform_collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.72, 0.84, TABLE_Z / 2])
platform_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.72, 0.84, TABLE_Z / 2],
                                      rgbaColor=[0.15, 0.40, 0.70, 1])
p.createMultiBody(baseMass=0, baseCollisionShapeIndex=platform_collision,
                  baseVisualShapeIndex=platform_visual,
                  basePosition=[CENTER[0], CENTER[1], TABLE_Z / 2])

robot = p.loadURDF('kuka_iiwa/model.urdf', basePosition=[-0.7, 0, 0], useFixedBase=True)
gripper = create_two_finger_gripper(robot)
for i in range(-1, p.getNumJoints(robot)):
    for j in range(-1, p.getNumJoints(gripper)):
        p.setCollisionFilterPair(robot, gripper, i, j, 0)

cube_collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[CUBE_SIZE / 2] * 3)
cube_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[CUBE_SIZE / 2] * 3,
                                  rgbaColor=[0.95, 0.25, 0.10, 1])
cube = p.createMultiBody(baseMass=0.2, baseCollisionShapeIndex=cube_collision,
                         baseVisualShapeIndex=cube_visual,
                         basePosition=[CENTER[0] + RADIUS_X, CENTER[1], CUBE_Z])
# As in Aleks's test, disable contact forces for the simulated grasp test.
for body in (robot, gripper):
    for link in range(-1, p.getNumJoints(body)):
        p.setCollisionFilterPair(body, cube, link, -1, 0)

p.resetDebugVisualizerCamera(cameraDistance=3.7, cameraYaw=45, cameraPitch=-35,
                             cameraTargetPosition=[-1.35, 0, 0.4])

# Colored belt tiles travel around the oval, making its motion visible.
# They are visual-only; the cube follows the same parametric track.
TILE_COUNT = 100
TILE_HALF = [0.035, 0.028, 0.006]
TILE_Z = TABLE_Z + 0.008
belt_tiles = []
for i in range(TILE_COUNT):
    visual = p.createVisualShape(
        p.GEOM_BOX, halfExtents=TILE_HALF,
        rgbaColor=([0.08, 0.13, 0.18, 1] if i % 2 else [0.92, 0.72, 0.18, 1])
    )
    tile = p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual,
                             basePosition=[CENTER[0], CENTER[1], TILE_Z])
    belt_tiles.append(tile)

elapsed = 0.0
attached = False

def cube_path(t):
    theta = ANGULAR_SPEED * t
    return np.array([CENTER[0] + RADIUS_X * math.cos(theta),
                     CENTER[1] + RADIUS_Y * math.sin(theta), CUBE_Z])

def step():
    global elapsed
    # Every tile visibly circulates, even after the cube is grasped.
    for i, tile in enumerate(belt_tiles):
        theta = ANGULAR_SPEED * elapsed + 2 * math.pi * i / TILE_COUNT
        x = CENTER[0] + RADIUS_X * math.cos(theta)
        y = CENTER[1] + RADIUS_Y * math.sin(theta)
        tangent = math.atan2(RADIUS_Y * math.cos(theta), -RADIUS_X * math.sin(theta))
        p.resetBasePositionAndOrientation(
            tile, [x, y, TILE_Z], p.getQuaternionFromEuler([0, 0, tangent])
        )
    if not attached:
        p.resetBasePositionAndOrientation(cube, cube_path(elapsed).tolist(), [0, 0, 0, 1])
        p.resetBaseVelocity(cube, [0, 0, 0], [0, 0, 0])
    p.stepSimulation()
    elapsed += DT

def joints():
    return np.array([p.getJointState(robot, j)[0] for j in range(JOINT_COUNT)])

def wrist_pose():
    state = p.getLinkState(robot, END_LINK, computeForwardKinematics=True)
    return np.array(state[4]), state[5]

def tcp_pose():
    wp, wq = wrist_pose()
    return wp + np.array(p.rotateVector(wq, TCP_OFFSET.tolist()))

def wrist_for_tcp(pos):
    return np.asarray(pos) - np.array(p.rotateVector(DOWN, TCP_OFFSET.tolist()))

lower = np.array([p.getJointInfo(robot, j)[8] for j in range(JOINT_COUNT)])
upper = np.array([p.getJointInfo(robot, j)[9] for j in range(JOINT_COUNT)])

def command_tcp(pos):
    # Single seeded IK solve per control tick, rather than costly candidate searches.
    target = wrist_for_tcp(pos)
    q = np.asarray(p.calculateInverseKinematics(
        robot, END_LINK, target.tolist(), targetOrientation=DOWN,
        lowerLimits=lower.tolist(), upperLimits=upper.tolist(),
        jointRanges=(upper - lower).tolist(), restPoses=joints().tolist(),
        maxNumIterations=40, residualThreshold=1e-3)[:JOINT_COUNT])
    q = np.clip(q, lower, upper)
    # A large IK jump can make the arm flicker. Bound each commanded step.
    current = joints()
    q = current + np.clip(q - current, -MAX_JOINT_CHANGE_PER_STEP, MAX_JOINT_CHANGE_PER_STEP)
    for j, angle in enumerate(q):
        p.setJointMotorControl2(robot, j, p.POSITION_CONTROL,
                                targetPosition=float(angle), force=MOTOR_FORCE,
                                maxVelocity=MAX_VELOCITY)

def track_for(duration, height_start, height_end):
    n = max(1, round(duration / DT))
    for k in range(n):
        u = (k + 1) / n
        # Predict ~one control interval ahead. Continuously follow the actual belt.
        desired = cube_path(elapsed + DT) + np.array([0, 0, height_start + u * (height_end - height_start)])
        command_tcp(desired)
        step()
    actual = tcp_pose()
    cube_pos = np.array(p.getBasePositionAndOrientation(cube)[0])
    error = np.linalg.norm(actual - (cube_pos + [0, 0, height_end]))
    print(f'TCP tracking error at height {height_end:.3f} m: {error:.4f} m', flush=True)
    return error

def attach_if_close():
    global attached
    cp, cq = p.getBasePositionAndOrientation(cube)
    actual_tcp = tcp_pose()
    error = np.linalg.norm(actual_tcp - np.asarray(cp))
    print(f'Contact error: {error:.4f} m (threshold {CONTACT_TOLERANCE:.3f} m)', flush=True)
    if error > CONTACT_TOLERANCE:
        raise RuntimeError('Robot did not reach moving cube. Grasp NOT attached.')
    wp, wq = wrist_pose()
    inv_p, inv_q = p.invertTransform(wp.tolist(), wq)
    rel_p, rel_q = p.multiplyTransforms(inv_p, inv_q, cp, cq)
    p.createConstraint(robot, END_LINK, cube, -1, p.JOINT_FIXED,
                       jointAxis=[0, 0, 0], parentFramePosition=rel_p,
                       childFramePosition=[0, 0, 0],
                       parentFrameOrientation=rel_q,
                       childFrameOrientation=[0, 0, 0])
    attached = True
    p.resetBaseVelocity(cube, [0, 0, 0], [0, 0, 0])
    print('SIMULATED GRASP ATTACHED — conveyor no longer moves cube', flush=True)

print(f'Belt ellipse radii: {RADIUS_X:.2f} m x {RADIUS_Y:.2f} m; speed: {ANGULAR_SPEED:.2f} rad/s', flush=True)
print(f'Robot max joint velocity: {MAX_VELOCITY:.1f} rad/s', flush=True)

try:
    # Fixed-point interception: let the belt bring the cube to a reachable TCP.
    # This avoids high-speed IK tracking while preserving full conveyor speed.
    pickup = np.array([CENTER[0] + RADIUS_X, CENTER[1], CUBE_Z])
    hover = pickup + np.array([0, 0, APPROACH_HEIGHT])
    print('STEP 1: Move above fixed pickup point:', np.round(hover, 3), flush=True)
    for _ in range(round(PREPOSITION_TIME / DT)):
        command_tcp(hover)
        step()
    print(f'Hover TCP error: {np.linalg.norm(tcp_pose() - hover):.4f} m', flush=True)

    print('STEP 2: Lower to pickup point while cube circulates', flush=True)
    # The cube can pass during descent; we will wait for its NEXT full pass.
    n_lower = round(1.4 / DT)
    for k in range(n_lower):
        u = (k + 1) / n_lower
        command_tcp(hover + (pickup - hover) * u)
        step()
    for _ in range(round(0.4 / DT)):
        command_tcp(pickup)
        step()
    fixed_error = float(np.linalg.norm(tcp_pose() - pickup))
    print(f'Fixed pickup TCP error: {fixed_error:.4f} m', flush=True)
    if fixed_error > 0.025:
        raise RuntimeError('Arm cannot hold pickup point accurately; no interception attempted.')

    print('STEP 3: Hold position and intercept at the closest point of the pass', flush=True)
    # The previous version attached at the FIRST sample within 35 mm.
    # At this belt speed that occurs ~10 simulation ticks before the cube
    # reaches the actual pickup point. Instead, wait for phase zero, when
    # the ellipse crosses its rightmost (robot-side) point.
    #
    # The cube is moved before p.stepSimulation() and elapsed advances after;
    # measure the actual cube position, not a future prediction.
    away = False
    previous_phase = None
    best_error = float('inf')
    best_phase = None
    caught = False
    for _ in range(round((2 * math.pi / ANGULAR_SPEED + 1.0) / DT)):
        command_tcp(pickup)
        step()
        cp = np.asarray(p.getBasePositionAndOrientation(cube)[0])
        error = float(np.linalg.norm(tcp_pose() - cp))
        # Phase of the ACTUAL cube position at the previous integration tick.
        phase = (ANGULAR_SPEED * (elapsed - DT) + math.pi) % (2 * math.pi) - math.pi
        if error > 0.20:
            away = True
        if away and error < best_error:
            best_error, best_phase = error, phase
        # Attach on the first tick at or just after the closest-approach
        # phase (0 rad), rather than the entry into a 35-mm window.
        crossed_pickup = (previous_phase is not None and
                          previous_phase < 0.0 <= phase and
                          abs(previous_phase) < 0.15)
        if away and crossed_pickup:
            print(f'Closest-pass error: {error:.4f} m at phase {phase:.4f} rad', flush=True)
            if error <= CONTACT_TOLERANCE:
                attach_if_close()
                caught = True
            else:
                print('Missed this pass; continuing to next revolution', flush=True)
            if caught:
                break
        previous_phase = phase
    if not caught:
        raise RuntimeError(f'No precise intercept; best error={best_error:.4f} m at phase={best_phase}')

    print('STEP 4: Lift intercepted cube', flush=True)
    lift_start = np.array(p.getBasePositionAndOrientation(cube)[0])
    lift_tcp_start = tcp_pose().copy()
    n_lift = round(LIFT_TIME / DT)
    for k in range(n_lift):
        u = (k + 1) / n_lift
        command_tcp(lift_tcp_start + np.array([0, 0, 0.22 * u]))
        step()
    for _ in range(60):
        command_tcp(lift_tcp_start + np.array([0, 0, 0.22]))
        step()
    height_change = float(p.getBasePositionAndOrientation(cube)[0][2] - lift_start[2])
    print(f'Lift height change: {height_change:.4f} m', flush=True)
    final = np.array(p.getBasePositionAndOrientation(cube)[0])
    print('Final cube position:', np.round(final, 4), flush=True)
    print('PASS: Precision fixed-point interception and lift' if height_change > 0.12
          else 'FAIL: Cube did not lift sufficiently', flush=True)
except (RuntimeError, p.error) as exc:
    print('TEST FAILED:', exc, flush=True)
finally:
    print('Simulation stays open; press Ctrl+C to close.', flush=True)
    try:
        while p.isConnected(client):
            step()
            time.sleep(DT)
    except KeyboardInterrupt:
        pass
    if p.isConnected(client):
        p.disconnect(client)
