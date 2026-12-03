"""Two-conveyor integration test: custom inverse kinematics + dual-arm handoff.

Run alongside end_effectors.py and object_interaction.py:
    python -u dual_arm_conveyor_handoff_custom_ik.py

Optional non-graphical mode for testing:
    python dual_arm_conveyor_handoff_v2.py --direct

Pickup: measured-position tracking ONLY inside a small zone near Robot A,
then stabilizing at the known inner-edge contact point (no entire-belt pursuit).
Use --fixed-pickup for the previously validated non-tracking interception.
Handoff and Robot B placement use Aleks's existing planning sequence,
but all inverse kinematics are solved by our own damped-least-squares equation.
No call to pybullet.calculateInverseKinematics or calculateJacobian is made.
After robot B releases, Conveyor B carries the cube around its ellipse.

NOTE: IK is OUR OWN implementation; PyBullet supplies current link poses only.
Belt tiles are VISUAL-ONLY. Belt loads are moved kinematically by code.
Finger and suction grasps remain simulated fixed constraints, not physical contacts.
Collision checks cover the rectangular platforms, not animated visual tiles.
This standalone test does NOT change main.py.
"""


import math
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pybullet as p
import pybullet_data

from end_effectors import (
    create_two_finger_gripper,
    create_suction_gripper
)
from object_interaction import ObjectInteraction

print("[STARTUP] Two-conveyor handoff test starting", flush=True)

# ============================================================
# CONFIGURATION
# ============================================================

DT = 1.0 / 240.0
END_LINK = 6
JOINT_COUNT = 7

MOVE_TIME = 0.85
MAX_VELOCITY = 3.5
MOTOR_FORCE = 300

SETTLE_TOLERANCE = 0.015
SETTLE_MAX_STEPS = 120

TABLE_HEIGHT = 0.35
CUBE_SIZE = 0.10
CUBE_Z = TABLE_HEIGHT + CUBE_SIZE / 2

# The former destination table is replaced with Conveyor B.

# One object first; retain the placed object to inspect the result.
MAX_OBJECTS = 1

# Proven conveyor settings from the precision interception test.
BELT_CENTER = np.array([-1.75, 0.0])  # Conveyor A (left)
BELT_B_CENTER = np.array([1.75, 0.0])  # Conveyor B (right)
BELT_RADIUS_X = 0.64
BELT_RADIUS_Y = 0.76
BELT_ANGULAR_SPEED = 1.10
BELT_HALF_EXTENTS = [0.72, 0.84, TABLE_HEIGHT / 2]
BELT_TILE_COUNT = 100
BELT_VISUAL_UPDATE_EVERY = 4  # 60 Hz visuals, 240 Hz loads + physics

# Local measured-cube-position following. Tracking is disabled beyond these
# XY distances from the inner-edge pickup position. The arm never pursues an
# object around the whole ellipse.
TRACK_WINDOW_X = 0.14
TRACK_WINDOW_Y = 0.24
TRACK_FOLLOW_GAIN = 0.20   # conservative proportional XY following
TRACK_MAX_SHIFT = 0.045  # do not move farther than 4.5 cm from pickup
TRACK_LOCK_RADIUS = 0.11  # taper motion to zero before contact
TRACK_MAX_PASSES = 2
TRACK_CAPTURE_MAX_ERROR = 0.022  # tighter than the 3.5 cm grasp limit
FIXED_PICKUP_MODE = "--fixed-pickup" in sys.argv

# After release, the destination belt takes over the object's pose using
# the ellipse nearest the actual release position (no instant distant jumps).
MAX_DESTINATION_SNAP = 0.035  # max allowed move onto the exact belt centerline

CONTACT_TOLERANCE = 0.035
PRECISION_GOAL = 0.010
PREPOSITION_TIME = 2.5
PRECISION_LIFT_TIME = 0.85
MAX_PICKUP_JOINT_CHANGE_PER_STEP = 0.055

GRIPPER_TCP = np.array([0.0, 0.0, 0.105])
SUCTION_TCP = np.array([0.0, 0.0, 0.065])

DOWN = p.getQuaternionFromEuler([np.pi, 0, 0])
SUCTION_SIDE = p.getQuaternionFromEuler(
    [0, -np.pi / 2, 0]
)

PREFERRED_HANDOFF = np.array([-0.20, 0.20, 0.75])
# Equivalent to the previously successful (1.12, 0.05) Table B placement,
# but exactly ON the destination conveyor's inner-edge oval track.
PREFERRED_PLACE = np.array([
    BELT_B_CENTER[0] - BELT_RADIUS_X * math.cos(0.065),
    BELT_B_CENTER[1] + BELT_RADIUS_Y * math.sin(0.065),
    CUBE_Z,
])

HANDOFF_ORIENTATIONS = [
    p.getQuaternionFromEuler([0, 0, 0]),
    p.getQuaternionFromEuler([0, 0, np.pi / 2]),
    p.getQuaternionFromEuler([0, np.pi / 2, 0]),
    p.getQuaternionFromEuler([0, -np.pi / 2, 0]),
]

PLACE_ORIENTATIONS = [
    p.getQuaternionFromEuler([roll, pitch, yaw])
    for roll in [0, np.pi / 2, -np.pi / 2, np.pi]
    for pitch in [0, np.pi / 2, -np.pi / 2]
    for yaw in [0, np.pi / 2, np.pi]
]

APPROACH_HEIGHTS = [0.12, 0.18, 0.25]

ARM_CLEARANCE = 0.001
CUBE_CLEARANCE = 0.005
PLACEMENT_CONTACT_TOLERANCE = 0.008

TRAJECTORY_SAMPLES = 24
JOINT_LIMIT_MARGIN = 0.12

# During simultaneous movement, keep additional
# separation between the two robot arms.
ROBOT_ROBOT_CLEARANCE = 0.025

# Robot B stops 12 cm before the final suction contact.
PREHANDOFF_OFFSET = np.array([0.12, 0, 0])

PRINT_COLLISION_SUMMARY = True

# Performance tracking.
TIMINGS = defaultdict(float)

# Reuse previously successful IK solutions as starting
# guesses. They are never used without recalculation.
IK_SEED_CACHE = {
    robot_key: []
    for robot_key in ["A", "B"]
}

# ============================================================
# OUR INVERSE KINEMATICS EQUATION (NO PYBULLET IK SOLVER)
# ------------------------------------------------------------
# e = [position_target - position_current, orientation_rotation_vector]
# Jv_i = axis_i CROSS (wrist_position - joint_i_position)
# Jw_i = axis_i
# dq = J.T @ inv(J @ J.T + lambda**2 * I) @ e
# q_next = clamp(q + dq, joint_limits)
#
# A small damping value gives good accuracy away from singularities.
# Increasing damping near a singularity keeps the updates well behaved.
# ============================================================
IK_DAMPING = 0.075
IK_ORIENTATION_WEIGHT = 0.70
IK_MAX_STEP_RAD = 0.17
IK_MAX_ITERATIONS = 150
IK_QUICK_ITERATIONS = 55
IK_POSITION_TOLERANCE = 0.006
IK_ORIENTATION_TOLERANCE = 0.045
IK_ACCEPT_POSITION = 0.028  # same thresholds as the prior project planner
IK_ACCEPT_ORIENTATION = 0.19
IK_POSITION_GAIN = 0.92
IK_SECONDARY_GAIN = 0.015
IK_NUMERIC_EPS = 1e-5

# Automatically fall back to our own finite-difference Jacobian if a robot's
# URDF link-frame convention differs from the geometric Jacobian assumption.
# Both approaches implement OUR formula; neither invokes PyBullet IK.
IK_USE_NUMERIC_JACOBIAN = {}
JOINT_LOCAL_AXES = {}


# ============================================================
# INITIALIZE PYBULLET
# ============================================================

# Optional --direct mode for headless verification (no GUI window).
DIRECT_MODE = "--direct" in sys.argv
physics_client = p.connect(p.DIRECT if DIRECT_MODE else p.GUI)

p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(DT)
p.setRealTimeSimulation(0)

p.loadURDF("plane.urdf")


# ============================================================
# TWO OVAL CONVEYORS — A (PICKUP) AND B (DESTINATION)
# ============================================================

# Same successful rectangular collision surface with visible oval tiles.
# Neither colored tile ring supplies friction or physical belt motion.
platform_collision = p.createCollisionShape(
    p.GEOM_BOX, halfExtents=BELT_HALF_EXTENTS
)


def create_conveyor(center, color, tile_colors):
    platform_visual = p.createVisualShape(
        p.GEOM_BOX, halfExtents=BELT_HALF_EXTENTS, rgbaColor=color
    )
    body = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=platform_collision,
        baseVisualShapeIndex=platform_visual,
        basePosition=[center[0], center[1], TABLE_HEIGHT / 2],
    )
    tiles = []
    for i in range(BELT_TILE_COUNT):
        tile_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.035, 0.028, 0.006],
            rgbaColor=tile_colors[i % len(tile_colors)],
        )
        tile = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=tile_visual,
            basePosition=[center[0], center[1], TABLE_HEIGHT + 0.008],
        )
        tiles.append(tile)
    return body, tiles


platform_a, tiles_a = create_conveyor(
    BELT_CENTER, [0.15, 0.40, 0.70, 1],
    [[0.08, 0.13, 0.18, 1], [0.92, 0.72, 0.18, 1]],
)
platform_b, tiles_b = create_conveyor(
    BELT_B_CENTER, [0.15, 0.55, 0.40, 1],
    [[0.08, 0.18, 0.14, 1], [0.28, 0.86, 0.56, 1]],
)

# ============================================================
# ROBOTS
# ============================================================

robot_a = p.loadURDF(
    "kuka_iiwa/model.urdf",
    basePosition=[-0.7, 0, 0],
    useFixedBase=True
)

robot_b = p.loadURDF(
    "kuka_iiwa/model.urdf",
    basePosition=[0.7, 0, 0],
    baseOrientation=p.getQuaternionFromEuler(
        [0, 0, np.pi]
    ),
    useFixedBase=True
)

gripper_a = create_two_finger_gripper(robot_a)
suction_b = create_suction_gripper(robot_b)

for robot, tool in [
    (robot_a, gripper_a),
    (robot_b, suction_b)
]:
    for i in range(-1, p.getNumJoints(robot)):
        for j in range(-1, p.getNumJoints(tool)):
            p.setCollisionFilterPair(
                robot, tool, i, j, 0
            )


# ============================================================
# PHYSICS HELPERS — BOTH BELTS KEEP RUNNING DURING ALL ARM MOTIONS
# ============================================================

elapsed = 0.0
step_counter = 0
conveyor_cube = None
conveyor_controls_cube = False
belt_b_cube = None
belt_b_controls_cube = False
belt_b_phase_offset = 0.0
belt_b_carry_orientation = [0, 0, 0, 1]


def ellipse_path(center, phase, height=CUBE_Z):
    return np.array([
        center[0] + BELT_RADIUS_X * math.cos(phase),
        center[1] + BELT_RADIUS_Y * math.sin(phase),
        height,
    ])


def cube_path(t):
    return ellipse_path(BELT_CENTER, BELT_ANGULAR_SPEED * t)


def update_tiles(tiles, center, t):
    for i, tile in enumerate(tiles):
        phase = BELT_ANGULAR_SPEED * t + 2 * math.pi * i / BELT_TILE_COUNT
        position = ellipse_path(center, phase, TABLE_HEIGHT + 0.008)
        tangent = math.atan2(
            BELT_RADIUS_Y * math.cos(phase),
            -BELT_RADIUS_X * math.sin(phase),
        )
        p.resetBasePositionAndOrientation(
            tile, position.tolist(), p.getQuaternionFromEuler([0, 0, tangent])
        )


def step():
    global elapsed, step_counter
    if step_counter % BELT_VISUAL_UPDATE_EVERY == 0:
        update_tiles(tiles_a, BELT_CENTER, elapsed)
        update_tiles(tiles_b, BELT_B_CENTER, elapsed)

    # Conveyor A controls an ungrasped cube. Never reset its pose while one
    # of ObjectInteraction's fixed constraints owns it.
    if conveyor_controls_cube and conveyor_cube is not None:
        p.resetBasePositionAndOrientation(
            conveyor_cube, cube_path(elapsed).tolist(), [0, 0, 0, 1]
        )
        p.resetBaseVelocity(conveyor_cube, [0, 0, 0], [0, 0, 0])

    # Robot B's released cube moves with the second conveyor. This is an
    # explicitly kinematic approximation of belt transport, not friction.
    if belt_b_controls_cube and belt_b_cube is not None:
        phase = BELT_ANGULAR_SPEED * elapsed + belt_b_phase_offset
        target = ellipse_path(BELT_B_CENTER, phase)
        p.resetBasePositionAndOrientation(
            belt_b_cube, target.tolist(), belt_b_carry_orientation
        )
        p.resetBaseVelocity(belt_b_cube, [0, 0, 0], [0, 0, 0])

    p.stepSimulation()
    elapsed += DT
    step_counter += 1


def register_cube_on_belt_b(cube):
    """Hand released cube to B belt at its nearest ellipse point.

    Must be called ONLY after ObjectInteraction.release_object(robot_b).
    """
    global belt_b_cube, belt_b_controls_cube
    global belt_b_phase_offset, belt_b_carry_orientation

    position, orientation = p.getBasePositionAndOrientation(cube)
    position = np.asarray(position)
    dx = (position[0] - BELT_B_CENTER[0]) / BELT_RADIUS_X
    dy = (position[1] - BELT_B_CENTER[1]) / BELT_RADIUS_Y
    phase = math.atan2(dy, dx)
    snapped = ellipse_path(BELT_B_CENTER, phase)
    snap_error = float(np.linalg.norm(snapped - position))

    if snap_error > MAX_DESTINATION_SNAP:
        raise RuntimeError(
            f"Robot B released cube too far from conveyor track: "
            f"snap={snap_error:.4f} m (limit {MAX_DESTINATION_SNAP:.3f} m)"
        )

    belt_b_cube = cube
    belt_b_phase_offset = phase - BELT_ANGULAR_SPEED * elapsed
    belt_b_carry_orientation = orientation
    belt_b_controls_cube = True
    print(
        f"Conveyor B now carries cube; initial belt alignment: "
        f"{snap_error * 1000:.1f} mm", flush=True
    )


def simulate(steps=30):
    for _ in range(steps):
        step()


def robot_name(robot):
    return "A" if robot == robot_a else "B"


def quintic(t):
    t = np.clip(t, 0.0, 1.0)
    return 6 * t**5 - 15 * t**4 + 10 * t**3


def timed(label, function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    seconds = time.perf_counter() - start
    TIMINGS[label] += seconds
    print(f"{label}: {seconds:.3f} seconds", flush=True)
    return result

# ============================================================
# ROBOT STATE
# ============================================================

def get_joints(robot):

    return np.array([
        p.getJointState(robot, j)[0]
        for j in range(JOINT_COUNT)
    ])


def get_wrist_pose(robot):

    state = p.getLinkState(
        robot,
        END_LINK,
        computeForwardKinematics=True
    )

    return state[4], state[5]


def get_cube_pose(cube):
    return p.getBasePositionAndOrientation(cube)


def get_limits(robot):

    lower = []
    upper = []

    for j in range(JOINT_COUNT):
        info = p.getJointInfo(robot, j)
        lower.append(info[8])
        upper.append(info[9])

    return np.array(lower), np.array(upper)


def orientation_error(q1, q2):

    dot = abs(np.dot(q1, q2))
    dot = np.clip(dot, -1.0, 1.0)

    return 2 * np.arccos(dot)


# ============================================================
# IK PLANNING CLIENT
# ============================================================

ik_client = p.connect(p.DIRECT)

p.setAdditionalSearchPath(
    pybullet_data.getDataPath(),
    physicsClientId=ik_client
)

ik_robot_a = p.loadURDF(
    "kuka_iiwa/model.urdf",
    basePosition=[-0.7, 0, 0],
    useFixedBase=True,
    physicsClientId=ik_client
)

ik_robot_b = p.loadURDF(
    "kuka_iiwa/model.urdf",
    basePosition=[0.7, 0, 0],
    baseOrientation=p.getQuaternionFromEuler(
        [0, 0, np.pi]
    ),
    useFixedBase=True,
    physicsClientId=ik_client
)

IK_COPY = {
    robot_a: ik_robot_a,
    robot_b: ik_robot_b
}

ik_plane = p.loadURDF(
    "plane.urdf",
    physicsClientId=ik_client
)

IK_TABLES = {}
for name, x, half in [
    ("Conveyor A", BELT_CENTER[0], BELT_HALF_EXTENTS),
    ("Conveyor B", BELT_B_CENTER[0], BELT_HALF_EXTENTS),
]:
    ghost_shape = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=half, physicsClientId=ik_client
    )
    ghost_body = p.createMultiBody(
        baseMass=0, baseCollisionShapeIndex=ghost_shape,
        basePosition=[x, 0, TABLE_HEIGHT / 2],
        physicsClientId=ik_client
    )
    IK_TABLES[name] = ghost_body

# ============================================================
# IK HELPERS
# ============================================================

def set_ghost_joints(ghost, joints):

    for j in range(JOINT_COUNT):
        p.resetJointState(
            ghost,
            j,
            float(joints[j]),
            physicsClientId=ik_client
        )


def validate_fk(
    ghost,
    angles,
    position,
    orientation
):

    set_ghost_joints(ghost, angles)

    state = p.getLinkState(
        ghost,
        END_LINK,
        computeForwardKinematics=True,
        physicsClientId=ik_client
    )

    actual_pos = np.array(state[4])
    actual_ori = state[5]

    pos_error = np.linalg.norm(
        actual_pos - np.array(position)
    )

    ori_error = orientation_error(
        actual_ori,
        orientation
    )

    return pos_error, ori_error


def remember_ik(robot, angles):

    key = robot_name(robot)
    cache = IK_SEED_CACHE[key]

    if all(
        np.linalg.norm(angles - old) > 0.1
        for old in cache
    ):
        cache.insert(0, angles.copy())

    del cache[8:]


def _quat_normalize(quat):
    q = np.asarray(quat, dtype=float)
    return q / max(np.linalg.norm(q), 1e-12)


def _quat_multiply(a, b):
    """Hamilton product of xyzw quaternions (defined by our code)."""
    ax, ay, az, aw = _quat_normalize(a)
    bx, by, bz, bw = _quat_normalize(b)
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=float)


def _rotation_vector(target_quat, current_quat):
    """World-frame axis-angle rotation required to reach target orientation."""
    target = _quat_normalize(target_quat)
    current = _quat_normalize(current_quat)
    error_quat = _quat_multiply(
        target, [-current[0], -current[1], -current[2], current[3]]
    )
    if error_quat[3] < 0:
        error_quat = -error_quat  # shortest rotation
    vector = error_quat[:3]
    length = np.linalg.norm(vector)
    if length < 1e-10:
        return 2.0 * vector
    angle = 2.0 * np.arctan2(length, error_quat[3])
    return angle * vector / length


def _fk_at(robot_body, q, client_id):
    """Evaluate forward kinematics, not inverse kinematics."""
    for joint in range(JOINT_COUNT):
        p.resetJointState(
            robot_body, joint, float(q[joint]), physicsClientId=client_id
        )
    state = p.getLinkState(
        robot_body, END_LINK, computeForwardKinematics=True,
        physicsClientId=client_id
    )
    return np.asarray(state[4], dtype=float), np.asarray(state[5], dtype=float)


def _get_jacobian_geometric(robot_body, q, client_id):
    """Calculate a 6x7 Jacobian ourselves from 7 revolute joint axes.

    For a revolute joint: d(position)/d(q_i) = z_i x (p_end - p_i)
    and d(orientation)/d(q_i) = z_i. The local axis is read from the
    URDF's joint metadata; all cross products are our own mathematics.
    """
    # For the ghost robot, set q. For the live robot, q is already present.
    if client_id == ik_client:
        set_ghost_joints(robot_body, q)

    poses = [
        p.getLinkState(
            robot_body, i, computeForwardKinematics=True,
            physicsClientId=client_id
        )
        for i in range(JOINT_COUNT)
    ]
    end = np.asarray(poses[END_LINK][4], dtype=float)
    orientation = np.asarray(poses[END_LINK][5], dtype=float)
    j = np.zeros((6, JOINT_COUNT))
    axes = JOINT_LOCAL_AXES[(client_id, robot_body)]

    for i in range(JOINT_COUNT):
        origin = np.asarray(poses[i][4], dtype=float)
        # Joint-axis direction is unchanged by its own revolute rotation.
        axis = np.asarray(p.rotateVector(poses[i][5], axes[i]), dtype=float)
        axis /= max(np.linalg.norm(axis), 1e-12)
        j[:3, i] = np.cross(axis, end - origin)
        j[3:, i] = axis
    return end, orientation, j


def _get_jacobian_numeric(robot_body, q, client_id):
    """Our own finite-difference Jacobian; safe URDF convention fallback."""
    center, orientation = _fk_at(robot_body, q, client_id)
    j = np.zeros((6, JOINT_COUNT))
    for i in range(JOINT_COUNT):
        perturbed = np.asarray(q, dtype=float).copy()
        perturbed[i] += IK_NUMERIC_EPS
        pos_plus, ori_plus = _fk_at(robot_body, perturbed, client_id)
        j[:3, i] = (pos_plus - center) / IK_NUMERIC_EPS
        j[3:, i] = _rotation_vector(ori_plus, orientation) / IK_NUMERIC_EPS
    _fk_at(robot_body, q, client_id)
    return center, orientation, j


def _get_custom_jacobian(robot_body, q, client_id):
    if IK_USE_NUMERIC_JACOBIAN.get((client_id, robot_body), False):
        return _get_jacobian_numeric(robot_body, q, client_id)
    return _get_jacobian_geometric(robot_body, q, client_id)


def _pose_residual(position, orientation, goal_position, goal_orientation):
    linear = np.asarray(goal_position, dtype=float) - np.asarray(position)
    angular = _rotation_vector(goal_orientation, orientation)
    return linear, angular


def _dls_joint_update(jacobian, linear_error, angular_error,
                      reference_offset=None, gain=1.0, max_step=IK_MAX_STEP_RAD):
    """OUR IK EQUATION: dq = J.T (J J.T + lambda^2 I)^(-1) error.

    The solve() operation is mathematically equivalent to the inverse but
    avoids explicitly calculating an inverse matrix (better conditioning).
    """
    weight = np.diag([1.0, 1.0, 1.0,
                      IK_ORIENTATION_WEIGHT, IK_ORIENTATION_WEIGHT,
                      IK_ORIENTATION_WEIGHT])
    weighted_j = weight @ jacobian
    error = weight @ np.concatenate([linear_error, angular_error])
    lam = IK_DAMPING
    matrix = weighted_j @ weighted_j.T + lam * lam * np.eye(6)
    update = weighted_j.T @ np.linalg.solve(matrix, error)
    if reference_offset is not None:
        # Mild 7-DOF redundancy preference towards an existing configuration.
        update += IK_SECONDARY_GAIN * reference_offset
    update *= gain
    largest = np.max(np.abs(update))
    if largest > max_step:
        update *= max_step / largest
    return update


def _pose_metric(linear, angular):
    return float(np.linalg.norm(linear) + 0.25 * np.linalg.norm(angular))


def _solve_ik_seed(ghost, seed, lower, upper, position, orientation,
                   reference, quick):
    """Iteratively apply OUR Jacobian DLS equation until the wrist converges."""
    q = np.clip(np.asarray(seed, dtype=float), lower, upper)
    max_iter = IK_QUICK_ITERATIONS if quick else IK_MAX_ITERATIONS
    best_q = q.copy()
    best_cost = float('inf')
    best_pos = float('inf')
    best_ori = float('inf')
    stall = 0
    previous_cost = float('inf')

    for iteration in range(max_iter):
        current_pos, current_ori, jac = _get_custom_jacobian(
            ghost, q, ik_client
        )
        linear, angular = _pose_residual(
            current_pos, current_ori, position, orientation
        )
        pos_err = float(np.linalg.norm(linear))
        ori_err = float(np.linalg.norm(angular))
        cost = _pose_metric(linear, angular)
        if cost < best_cost:
            best_cost = cost
            best_q = q.copy()
            best_pos, best_ori = pos_err, ori_err

        if pos_err <= IK_POSITION_TOLERANCE and ori_err <= IK_ORIENTATION_TOLERANCE:
            break

        if previous_cost - cost < 2e-6:
            stall += 1
        else:
            stall = 0
        previous_cost = cost
        if stall >= 12 and iteration >= 18:
            break

        update = _dls_joint_update(
            jac, linear, angular,
            reference_offset=np.asarray(reference) - q,
            max_step=IK_MAX_STEP_RAD
        )

        # Backtracking keeps a single step from increasing pose error.
        improved = False
        for scale in (1.0, 0.5, 0.25):
            candidate = np.clip(q + update * scale, lower, upper)
            candidate_pos, candidate_ori = _fk_at(ghost, candidate, ik_client)
            candidate_linear, candidate_angular = _pose_residual(
                candidate_pos, candidate_ori, position, orientation
            )
            if _pose_metric(candidate_linear, candidate_angular) < cost + 1e-8:
                q = candidate
                improved = True
                break
        if not improved:
            break

    # Keep the best pose encountered, even when an iteration was backtracked.
    _fk_at(ghost, best_q, ik_client)
    return best_q, best_pos, best_ori


def calculate_ik(robot, position, orientation, reference=None, quick=False):
    """Solve a full 6D pose using OUR equation, NOT PyBullet's IK function."""
    position = np.asarray(position, dtype=float)
    orientation = _quat_normalize(orientation)
    current = get_joints(robot)
    if reference is None:
        reference = current
    reference = np.asarray(reference, dtype=float)
    ghost = IK_COPY[robot]
    lower, upper = get_limits(robot)

    seeds = [reference, current]
    if not quick:
        seeds += IK_SEED_CACHE[robot_name(robot)][:3]
        seeds += [
            np.zeros(JOINT_COUNT),
            np.array([0, 0.3, 0, -1, 0, 0.5, 0]),
            np.array([0, -0.3, 0, -1, 0, 0.5, 0]),
        ]

    best = None
    best_score = float('inf')
    best_pose_error = (float('inf'), float('inf'))
    attempted_seeds = []
    for seed in seeds:
        if any(np.linalg.norm(seed - prior) < 1e-5 for prior in attempted_seeds):
            continue
        attempted_seeds.append(np.asarray(seed, dtype=float))
        angles, pos_error, ori_error = _solve_ik_seed(
            ghost, seed, lower, upper, position, orientation, reference, quick
        )
        if pos_error > IK_ACCEPT_POSITION or ori_error > IK_ACCEPT_ORIENTATION:
            if pos_error + 0.25 * ori_error < sum((best_pose_error[0],
                                                  0.25 * best_pose_error[1])):
                best_pose_error = (pos_error, ori_error)
            continue
        score = (np.linalg.norm(angles - reference)
                 + 2.0 * pos_error + ori_error)
        if score < best_score:
            best = angles.copy()
            best_score = score
        if quick and best is not None:
            break
        # One good answer near the reference is enough; avoid costly seed search.
        if best is not None and score < 0.32:
            break

    if best is None:
        raise RuntimeError(
            f"Robot {robot_name(robot)}: custom DLS IK could not reach "
            f"{np.round(position, 4)} "
            f"(best errors: {best_pose_error[0]:.3f} m, "
            f"{best_pose_error[1]:.3f} rad)"
        )
    remember_ik(robot, best)
    return best


def calibrate_our_jacobians():
    """Check our geometric J against our finite differences once per robot."""
    for robot, ghost in IK_COPY.items():
        key = (ik_client, ghost)
        JOINT_LOCAL_AXES[key] = [
            np.asarray(p.getJointInfo(
                ghost, j, physicsClientId=ik_client
            )[13], dtype=float) for j in range(JOINT_COUNT)
        ]
        sample = np.array([0.12, -0.18, 0.15, -0.60, 0.12, 0.23, -0.10])
        original = get_joints(robot)
        _, _, geometric_j = _get_jacobian_geometric(ghost, sample, ik_client)
        _, _, numeric_j = _get_jacobian_numeric(ghost, sample, ik_client)
        discrepancy = float(np.max(np.abs(geometric_j - numeric_j)))
        use_numeric = discrepancy > 0.03
        IK_USE_NUMERIC_JACOBIAN[key] = use_numeric
        _fk_at(ghost, original, ik_client)
        method = 'our finite-difference Jacobian' if use_numeric else 'our geometric Jacobian'
        print(
            f'Robot {robot_name(robot)} custom IK: {method} '
            f'(calibration difference {discrepancy:.4f})', flush=True
        )


# Initialize all 7-DOF Jacobians before the first arm motion.
calibrate_our_jacobians()


# ============================================================
# OBJECT TRANSFORMS
# ============================================================

def wrist_for_tcp(tcp_world, orientation, tcp):

    offset = p.rotateVector(
        orientation,
        list(tcp)
    )

    return np.array(tcp_world) - np.array(offset)


def relative_cube_pose(robot, cube):

    wp, wq = get_wrist_pose(robot)
    cp, cq = get_cube_pose(cube)

    inv_p, inv_q = p.invertTransform(wp, wq)

    return p.multiplyTransforms(
        inv_p, inv_q, cp, cq
    )


def wrist_for_cube_pose(
    cube_position,
    cube_orientation,
    relative_position,
    relative_orientation
):

    inv_p, inv_q = p.invertTransform(
        relative_position,
        relative_orientation
    )

    wp, wq = p.multiplyTransforms(
        list(cube_position),
        list(cube_orientation),
        inv_p,
        inv_q
    )

    return np.array(wp), wq


# ============================================================
# COLLISION CHECKING
# ============================================================

def cube_vertical_half_extent(orientation):

    matrix = np.array(
        p.getMatrixFromQuaternion(orientation)
    ).reshape(3, 3)

    return float(
        (CUBE_SIZE / 2)
        * np.sum(np.abs(matrix[2, :]))
    )


def cube_pose_from_ghost(ghost, relative_b):

    state = p.getLinkState(
        ghost,
        END_LINK,
        computeForwardKinematics=True,
        physicsClientId=ik_client
    )

    cp, cq = p.multiplyTransforms(
        state[4],
        state[5],
        relative_b[0],
        relative_b[1]
    )

    return np.array(cp), cq


def cube_clearance_valid(
    cube_position,
    cube_orientation,
    allow_table_b_contact=False
):

    cube_bottom = (
        cube_position[2]
        - cube_vertical_half_extent(cube_orientation)
    )

    for name, x, half_x, half_y in [
        ("Conveyor A", BELT_CENTER[0], BELT_HALF_EXTENTS[0], BELT_HALF_EXTENTS[1]),
        ("Conveyor B", BELT_B_CENTER[0], BELT_HALF_EXTENTS[0], BELT_HALF_EXTENTS[1]),
    ]:
        overlap = (
            abs(cube_position[0] - x) < half_x + CUBE_SIZE / 2
            and abs(cube_position[1]) < half_y + CUBE_SIZE / 2
        )

        if not overlap:
            continue

        required = TABLE_HEIGHT + CUBE_CLEARANCE

        if name == "Conveyor B" and allow_table_b_contact:
            required = (
                TABLE_HEIGHT
                - PLACEMENT_CONTACT_TOLERANCE
            )

        if cube_bottom < required:
            return (
                False,
                f"carried cube / {name}",
                cube_bottom - TABLE_HEIGHT
            )

    return True, None, None


def configuration_valid(
    robot,
    joints,
    relative_b=None,
    allow_table_b_contact=False
):

    lower, upper = get_limits(robot)

    if np.any(joints < lower - 1e-4):
        return False, "joint lower limit", None

    if np.any(joints > upper + 1e-4):
        return False, "joint upper limit", None

    ghost = IK_COPY[robot]
    set_ghost_joints(ghost, joints)

    p.performCollisionDetection(
        physicsClientId=ik_client
    )

    for name, table in IK_TABLES.items():

        contacts = p.getClosestPoints(
            ghost,
            table,
            distance=ARM_CLEARANCE,
            physicsClientId=ik_client
        )

        moving = [
            c for c in contacts
            if c[3] != -1
        ]

        if moving:
            closest = min(moving, key=lambda c: c[8])
            return (
                False,
                f"robot arm / {name} (link {closest[3]})",
                float(closest[8])
            )

    contacts = p.getClosestPoints(
        ghost,
        ik_plane,
        distance=ARM_CLEARANCE,
        physicsClientId=ik_client
    )

    moving = [
        c for c in contacts
        if c[3] != -1
    ]

    if moving:
        closest = min(moving, key=lambda c: c[8])
        return (
            False,
            f"robot arm / ground (link {closest[3]})",
            float(closest[8])
        )

    if relative_b is not None:

        cp, cq = cube_pose_from_ghost(
            ghost,
            relative_b
        )

        valid, reason, distance = cube_clearance_valid(
            cp,
            cq,
            allow_table_b_contact
        )

        if not valid:
            return False, reason, distance

    return True, None, None


def validate_joint_path(
    robot,
    start,
    target,
    relative_b=None,
    allow_final_contact=False
):

    start = np.array(start)
    target = np.array(target)

    for t in np.linspace(0, 1, TRAJECTORY_SAMPLES):

        joints = start + quintic(t) * (target - start)

        valid, reason, distance = configuration_valid(
            robot,
            joints,
            relative_b=relative_b,
            allow_table_b_contact=allow_final_contact
        )

        if not valid:
            return False, reason, distance

    return True, None, None


def robots_separated(joints_a, joints_b):

    set_ghost_joints(ik_robot_a, joints_a)
    set_ghost_joints(ik_robot_b, joints_b)

    contacts = p.getClosestPoints(
        ik_robot_a,
        ik_robot_b,
        distance=ROBOT_ROBOT_CLEARANCE,
        physicsClientId=ik_client
    )

    moving_contacts = [
        c for c in contacts
        if c[3] != -1 and c[4] != -1
    ]

    if moving_contacts:
        return False

    return True


def validate_coordinated_path(
    start_a,
    target_a,
    start_b,
    target_b
):

    for t in np.linspace(0, 1, TRAJECTORY_SAMPLES):

        s = quintic(t)

        qa = start_a + s * (target_a - start_a)
        qb = start_b + s * (target_b - start_b)

        if not robots_separated(qa, qb):
            return False

    return True


# ============================================================
# JOINT MOTION
# ============================================================

def command_joints(robot, target):

    for j in range(JOINT_COUNT):
        p.setJointMotorControl2(
            robot,
            j,
            p.POSITION_CONTROL,
            targetPosition=float(target[j]),
            force=MOTOR_FORCE,
            maxVelocity=MAX_VELOCITY
        )


def required_duration(start, target, requested):

    max_change = np.max(
        np.abs(target - start)
    )

    minimum = (
        1.875 * max_change / MAX_VELOCITY
    )

    return max(requested, minimum)


def settle_robots(targets):

    for _ in range(SETTLE_MAX_STEPS):

        for robot, target in targets:
            command_joints(robot, target)

        step()

        if all(
            np.linalg.norm(get_joints(robot) - target)
            < SETTLE_TOLERANCE
            for robot, target in targets
        ):
            break

    for robot, target in targets:

        error = np.linalg.norm(
            get_joints(robot) - target
        )

        print(
            f"Robot {robot_name(robot)} "
            f"joint error: {error:.4f} rad"
        )

        if error > 0.20:
            raise RuntimeError(
                f"Robot {robot_name(robot)} "
                "failed to reach joint target"
            )


def move_joints(robot, target, duration=MOVE_TIME):

    start = get_joints(robot)
    target = np.array(target[:7], dtype=float)

    duration = required_duration(
        start,
        target,
        duration
    )

    steps = max(1, int(duration / DT))

    for k in range(steps):

        s = quintic((k + 1) / steps)

        command_joints(
            robot,
            start + s * (target - start)
        )

        step()

    settle_robots([(robot, target)])


def move_both(
    target_a,
    target_b,
    duration=MOVE_TIME
):

    start_a = get_joints(robot_a)
    start_b = get_joints(robot_b)

    target_a = np.array(target_a, dtype=float)
    target_b = np.array(target_b, dtype=float)

    if not validate_coordinated_path(
        start_a,
        target_a,
        start_b,
        target_b
    ):
        raise RuntimeError(
            "Coordinated handoff trajectory "
            "has a robot-robot collision risk"
        )

    duration = max(
        required_duration(start_a, target_a, duration),
        required_duration(start_b, target_b, duration)
    )

    steps = max(1, int(duration / DT))

    print(
        "Moving Robot A and Robot B simultaneously"
    )

    for k in range(steps):

        s = quintic((k + 1) / steps)

        qa = start_a + s * (target_a - start_a)
        qb = start_b + s * (target_b - start_b)

        command_joints(robot_a, qa)
        command_joints(robot_b, qb)

        step()

    settle_robots([
        (robot_a, target_a),
        (robot_b, target_b)
    ])


def move_pose(robot, position, orientation):

    target = calculate_ik(
        robot,
        position,
        orientation
    )

    move_joints(robot, target)

    actual_pos, actual_ori = get_wrist_pose(robot)

    pos_error = np.linalg.norm(
        np.array(actual_pos) - np.array(position)
    )

    ori_error = orientation_error(
        actual_ori,
        orientation
    )

    print(
        f"Robot {robot_name(robot)} "
        f"position error: {pos_error:.4f} m | "
        f"orientation error: {ori_error:.4f} rad"
    )

    if pos_error > 0.06 or ori_error > 0.25:
        raise RuntimeError(
            f"Robot {robot_name(robot)} "
            "failed to reach requested pose"
        )


def move_tcp(robot, target, orientation, tcp):

    wrist = wrist_for_tcp(
        target,
        orientation,
        tcp
    )

    print(
        f"Robot {robot_name(robot)} "
        "moving TCP to:",
        np.round(target, 4)
    )

    move_pose(robot, wrist, orientation)


# ============================================================
# CREATE CUBE ON THE MOVING BELT
# ============================================================

def create_cube(position):

    collision = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=[CUBE_SIZE / 2] * 3
    )

    visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[CUBE_SIZE / 2] * 3,
        rgbaColor=[0.9, 0.2, 0.1, 1]
    )

    cube = p.createMultiBody(
        baseMass=0.2,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=position.tolist()
    )

    for body in [
        robot_a,
        robot_b,
        gripper_a,
        suction_b
    ]:
        for link in range(-1, p.getNumJoints(body)):
            p.setCollisionFilterPair(
                body,
                cube,
                link,
                -1,
                0
            )

    return cube


# ============================================================
# PRECISION FIXED-POINT INTERCEPTION (SUCCESSFULLY TESTED BY TEAM)
# ============================================================

PICKUP = np.array([
    BELT_CENTER[0] + BELT_RADIUS_X,
    BELT_CENTER[1],
    CUBE_Z
])


def robot_a_tcp_pose():
    wrist_position, wrist_orientation = get_wrist_pose(robot_a)
    offset = p.rotateVector(wrist_orientation, GRIPPER_TCP.tolist())
    return np.array(wrist_position) + np.array(offset)


def command_precision_tcp(target_tcp):
    """One resolved-rate custom IK step per physics frame for fast tracking.

    Unlike planning-time IK this is a servo controller: we calculate J from
    actual joint states and command ONE damped-least-squares joint update.
    This supports continuous local tracking without a heavy multi-seed solve.
    """
    wrist = wrist_for_tcp(target_tcp, DOWN, GRIPPER_TCP)
    lower, upper = get_limits(robot_a)
    current = get_joints(robot_a)
    # Evaluate FK/J on our separate planning clone; NEVER reset live robot joints.
    # This also makes the finite-difference fallback safe during belt tracking.
    current_pos, current_ori, jac = _get_custom_jacobian(
        ik_robot_a, current, ik_client
    )
    linear, angular = _pose_residual(
        current_pos, current_ori, wrist, DOWN
    )
    update = _dls_joint_update(
        jac, linear, angular, gain=0.55,
        max_step=MAX_PICKUP_JOINT_CHANGE_PER_STEP
    )
    candidate = np.clip(current + update, lower, upper)
    command_joints(robot_a, candidate)


def intercept_moving_cube(cube):
    global conveyor_controls_cube

    interaction = ObjectInteraction(robot_a, robot_b, cube)
    hover = PICKUP + np.array([0, 0, 0.18])

    print("\nSTEP 1: Preposition Robot A above Conveyor A inner pickup point",
          np.round(hover, 3), flush=True)
    for _ in range(round(PREPOSITION_TIME / DT)):
        command_precision_tcp(hover)
        step()
    hover_error = float(np.linalg.norm(robot_a_tcp_pose() - hover))
    print(f"Hover TCP error: {hover_error:.4f} m", flush=True)

    print("STEP 2: Lower Robot A to the reachable pickup height",
          np.round(PICKUP, 3), flush=True)
    n = round(1.4 / DT)
    for k in range(n):
        u = (k + 1) / n
        command_precision_tcp(hover + (PICKUP - hover) * u)
        step()
    for _ in range(round(0.4 / DT)):
        command_precision_tcp(PICKUP)
        step()
    pickup_error = float(np.linalg.norm(robot_a_tcp_pose() - PICKUP))
    print(f"Pickup TCP error: {pickup_error:.4f} m", flush=True)
    if pickup_error > 0.025:
        raise RuntimeError("Robot A cannot hold the pickup point accurately")

    if FIXED_PICKUP_MODE:
        print("STEP 3: Baseline fixed-point interception (--fixed-pickup)", flush=True)
    else:
        print("STEP 3: Continuous local tracking using ACTUAL cube positions", flush=True)
        print(f"Local zone: +/-{TRACK_WINDOW_X:.2f} m X, "
              f"+/-{TRACK_WINDOW_Y:.2f} m Y around {np.round(PICKUP[:2], 3)}",
              flush=True)
        print("Outside zone: arm holds inner-edge position; near contact: stabilizes.",
              flush=True)

    armed = False
    caught = False
    tracked_steps = 0
    passes = 0
    best_error = float("inf")
    previous_cube_pos = None

    max_steps = round((TRACK_MAX_PASSES * 2 * math.pi / BELT_ANGULAR_SPEED + 1) / DT)
    for _ in range(max_steps):
        before = np.asarray(get_cube_pose(cube)[0], dtype=float)
        # Arm only engages when the cube approaches from the negative-Y side
        # of the inner edge. Determine direction from measured positions,
        # NOT from a future-trajectory prediction.
        rising = (previous_cube_pos is not None and
                  before[1] > previous_cube_pos[1] + 1e-6)
        if before[1] < PICKUP[1] - 0.12:
            armed = True

        in_window = (
            abs(before[0] - PICKUP[0]) <= TRACK_WINDOW_X and
            abs(before[1] - PICKUP[1]) <= TRACK_WINDOW_Y
        )
        moving_in = armed and in_window and rising and before[1] <= PICKUP[1]
        target = PICKUP.copy()
        if moving_in and not FIXED_PICKUP_MODE:
            # A bounded proportional position tracker. It follows the
            # measured cube near Robot A, but its XY shift is capped.
            # Taper near the exact inner-edge contact point so the arm can
            # make a stable fast-belt catch rather than chasing past it.
            distance = float(np.linalg.norm(before[:2] - PICKUP[:2]))
            taper = float(np.clip(
                (distance - 0.025) / (TRACK_LOCK_RADIUS - 0.025),
                0.0, 1.0
            ))
            delta = np.clip(
                TRACK_FOLLOW_GAIN * taper * (before[:2] - PICKUP[:2]),
                -TRACK_MAX_SHIFT, TRACK_MAX_SHIFT
            )
            target[:2] += delta
            tracked_steps += 1

        command_precision_tcp(target)
        step()
        after = np.asarray(get_cube_pose(cube)[0], dtype=float)
        error = float(np.linalg.norm(robot_a_tcp_pose() - after))

        # Closest passing point detected by the measured Y sign change.
        # No trajectory-phase estimate or kinematic prediction is used.
        crossing = (armed and before[1] < PICKUP[1] <= after[1]
                    and abs(after[0] - PICKUP[0]) < 0.02)
        if crossing:
            passes += 1
            best_error = min(best_error, error)
            print(f"Local tracking pass {passes}: TCP error {error:.4f} m ",
                  f"(tracking ticks so far: {tracked_steps})", flush=True)
            if error <= TRACK_CAPTURE_MAX_ERROR and error <= CONTACT_TOLERANCE:
                if not interaction.robot_a_grasp():
                    raise RuntimeError("ObjectInteraction rejected Robot A pickup")
                # Critically: disable Conveyor A control BEFORE next step.
                conveyor_controls_cube = False
                p.resetBaseVelocity(cube, [0, 0, 0], [0, 0, 0])
                print("Cube ownership: Robot A; both belts remain moving", flush=True)
                caught = True
                if error > PRECISION_GOAL:
                    print(f"NOTE: pickup is inside grasp tolerance but above "
                          f"{PRECISION_GOAL:.3f} m precision goal", flush=True)
                break
            print("Missed contact; re-center and retry next belt pass", flush=True)
            armed = False

        previous_cube_pos = before

    if not caught:
        raise RuntimeError(
            f"Local pickup unsuccessful after {passes} closest passes; "
            f"best intercept error {best_error:.4f} m; "
            f"tracking ticks {tracked_steps}"
        )

    print("STEP 4: Lift the intercepted cube", flush=True)
    initial_z = float(get_cube_pose(cube)[0][2])
    initial_tcp = robot_a_tcp_pose().copy()
    n_lift = round(PRECISION_LIFT_TIME / DT)
    for k in range(n_lift):
        u = (k + 1) / n_lift
        command_precision_tcp(initial_tcp + [0, 0, 0.22 * u])
        step()
    for _ in range(60):
        command_precision_tcp(initial_tcp + [0, 0, 0.22])
        step()
    lifted_z = float(get_cube_pose(cube)[0][2])
    print(f"Lift height change: {lifted_z - initial_z:.4f} m", flush=True)
    if lifted_z - initial_z < 0.12:
        raise RuntimeError("Robot A did not lift the cube sufficiently")
    if interaction.object_owner != robot_a:
        raise RuntimeError("Ownership lost during lift")
    print("PASS: Local moving-conveyor pickup and lift", flush=True)
    return interaction


# ============================================================
# HANDOFF PLANNING
# ============================================================

def find_handoff(relative_a):

    print("Searching for handoff...")

    positions = [
        PREFERRED_HANDOFF,
        PREFERRED_HANDOFF + [0, -0.10, 0],
        PREFERRED_HANDOFF + [0.10, 0, 0],
        PREFERRED_HANDOFF + [0, 0, -0.10],
    ]

    positions += [
        np.array([x, y, z])
        for x in [-0.20, -0.10, 0, 0.10]
        for y in [0, 0.10, 0.20]
        for z in [0.65, 0.75]
    ]

    for position in positions:

        for orientation in HANDOFF_ORIENTATIONS:

            a_wp, a_wq = wrist_for_cube_pose(
                position,
                orientation,
                *relative_a
            )

            try:

                calculate_ik(robot_a, a_wp, a_wq)

                contact = (
                    position
                    + np.array([CUBE_SIZE / 2, 0, 0])
                )

                b_wp = wrist_for_tcp(
                    contact,
                    SUCTION_SIDE,
                    SUCTION_TCP
                )

                b_joints = calculate_ik(
                    robot_b,
                    b_wp,
                    SUCTION_SIDE
                )

                pre_wp = wrist_for_tcp(
                    contact + PREHANDOFF_OFFSET,
                    SUCTION_SIDE,
                    SUCTION_TCP
                )

                calculate_ik(
                    robot_b,
                    pre_wp,
                    SUCTION_SIDE,
                    reference=b_joints
                )

                print(
                    "Selected handoff:",
                    np.round(position, 4)
                )

                return position, orientation

            except RuntimeError:
                continue

    raise RuntimeError(
        "No shared handoff pose found"
    )


# ============================================================
# FAST PLACEMENT PLANNING
# ============================================================

def placement_positions():
    """Use inner-edge belt B positions, reachable from the Robot B side.

    Every candidate lies ON the ellipse. Unlike the old rectangular-table
    grid, the arm will not release a cube at an off-belt location.
    """
    # Preserve the known-good 5 cm Y offset as the first candidate.
    offsets = [-0.065, 0.065, 0.0, -0.10, 0.10,
               -0.15, 0.15, -0.21, 0.21, -0.27, 0.27]
    return [PREFERRED_PLACE.copy()] + [
        ellipse_path(BELT_B_CENTER, math.pi + offset)
        for offset in offsets[1:]
    ]


def waypoint_positions(current, target):

    middle = (np.array(current) + np.array(target)) / 2

    return [
        np.array([middle[0], middle[1], 0.80]),
        np.array([0.25, 0.10, 0.80]),
        np.array([0.35, 0.00, 0.80]),
        np.array([0.45, 0.10, 0.75]),
        np.array([0.55, 0.00, 0.75]),
        np.array([0.65, 0.00, 0.70]),
    ]


def try_placement(
    position,
    orientation,
    height,
    relative_b,
    current_joints,
    current_cube_pos,
    current_cube_ori,
    rejection_counts,
    quick=True
):

    above = position + np.array([0, 0, height])

    above_wp, above_wq = wrist_for_cube_pose(
        above,
        orientation,
        *relative_b
    )

    place_wp, place_wq = wrist_for_cube_pose(
        position,
        orientation,
        *relative_b
    )

    try:

        above_joints = calculate_ik(
            robot_b,
            above_wp,
            above_wq,
            reference=current_joints,
            quick=quick
        )

        place_joints = calculate_ik(
            robot_b,
            place_wp,
            place_wq,
            reference=above_joints,
            quick=quick
        )

    except RuntimeError:
        rejection_counts["IK failure"] += 1
        return None

    final_ok, reason, _ = configuration_valid(
        robot_b,
        place_joints,
        relative_b=relative_b,
        allow_table_b_contact=True
    )

    if not final_ok:
        rejection_counts["destination: " + reason] += 1
        return None

    lowering_ok, reason, _ = validate_joint_path(
        robot_b,
        above_joints,
        place_joints,
        relative_b=relative_b,
        allow_final_contact=True
    )

    if not lowering_ok:
        rejection_counts["lowering: " + reason] += 1
        return None

    transport_ok, reason, _ = validate_joint_path(
        robot_b,
        current_joints,
        above_joints,
        relative_b=relative_b
    )

    if transport_ok:

        return {
            "position": position,
            "height": height,
            "orientation": orientation,
            "path": [above_joints, place_joints],
            "path_type": "direct"
        }

    rejection_counts["transport: " + reason] += 1

    above_cube = position + np.array([0, 0, height])

    for waypoint in waypoint_positions(
        current_cube_pos,
        above_cube
    ):

        wp, wq = wrist_for_cube_pose(
            waypoint,
            current_cube_ori,
            *relative_b
        )

        try:

            waypoint_joints = calculate_ik(
                robot_b,
                wp,
                wq,
                reference=current_joints,
                quick=True
            )

        except RuntimeError:
            continue

        first_ok, _, _ = validate_joint_path(
            robot_b,
            current_joints,
            waypoint_joints,
            relative_b=relative_b
        )

        if not first_ok:
            continue

        second_ok, _, _ = validate_joint_path(
            robot_b,
            waypoint_joints,
            above_joints,
            relative_b=relative_b
        )

        if not second_ok:
            continue

        return {
            "position": position,
            "height": height,
            "orientation": orientation,
            "path": [
                waypoint_joints,
                above_joints,
                place_joints
            ],
            "path_type": "waypoint"
        }

    return None


def find_place(relative_b, cube):

    print("Searching for placement (fast progressive mode)...")

    start_time = time.perf_counter()

    current_joints = get_joints(robot_b)
    current_cube_pos, current_cube_ori = get_cube_pose(cube)

    current_cube_pos = np.array(current_cube_pos)

    positions = placement_positions()

    rejection_counts = Counter()
    checked = 0

    # First pass: preferred locations and a small
    # orientation set, with the shortest approach.
    fast_positions = positions[:4]
    fast_orientations = PLACE_ORIENTATIONS[:12]

    for position in fast_positions:

        for orientation in fast_orientations:

            checked += 1

            result = try_placement(
                position,
                orientation,
                0.12,
                relative_b,
                current_joints,
                current_cube_pos,
                current_cube_ori,
                rejection_counts,
                quick=True
            )

            if result is not None:

                elapsed = time.perf_counter() - start_time

                print("FAST PLACEMENT FOUND")
                print("Candidates checked:", checked)
                print("Planning time:", round(elapsed, 3), "s")
                print(
                    "Selected placement:",
                    np.round(result["position"], 4)
                )
                print("Path type:", result["path_type"])

                return result

    # Fallback: all positions, orientations, and heights.
    print("Fast search failed; expanding search...")

    for position in positions:

        for orientation in PLACE_ORIENTATIONS:

            for height in APPROACH_HEIGHTS:

                checked += 1

                result = try_placement(
                    position,
                    orientation,
                    height,
                    relative_b,
                    current_joints,
                    current_cube_pos,
                    current_cube_ori,
                    rejection_counts,
                    quick=False
                )

                if result is not None:

                    elapsed = time.perf_counter() - start_time

                    print("FALLBACK PLACEMENT FOUND")
                    print("Candidates checked:", checked)
                    print(
                        "Planning time:",
                        round(elapsed, 3),
                        "s"
                    )
                    print(
                        "Selected placement:",
                        np.round(result["position"], 4)
                    )
                    print("Path type:", result["path_type"])

                    return result

    if PRINT_COLLISION_SUMMARY:

        print("\nPATH REJECTION SUMMARY")

        for reason, count in rejection_counts.most_common():
            print(f"{reason}: {count}")

    raise RuntimeError(
        "No validated placement path found"
    )


# ============================================================
# ADAPTIVE RETREAT
# ============================================================

def retreat_robot_b(cube, relative_b):

    current_pos, current_ori = get_cube_pose(cube)
    current_pos = np.array(current_pos)

    offsets = [
        [0.05, 0, 0],
        [0.10, 0, 0],
        [0.05, 0, 0.05],
        [0, 0, 0.05],
        [0, -0.05, 0],
        [0, 0.05, 0],
    ]

    for offset in offsets:

        wp, wq = wrist_for_cube_pose(
            current_pos + np.array(offset),
            current_ori,
            *relative_b
        )

        try:

            calculate_ik(robot_b, wp, wq)

            print("Valid retreat offset:", offset)

            move_pose(robot_b, wp, wq)
            return

        except RuntimeError:
            print("Rejected retreat:", offset)

    raise RuntimeError("Robot B cannot retreat")


# ============================================================
# OBJECT TRANSFER
# ============================================================

home_a = get_joints(robot_a)
home_b = get_joints(robot_b)


def transfer_object(cube, interaction):
    # Robot A already holds the moving cube and has lifted it.
    # Reuse Aleks's existing handoff, trajectory, collision, and placement pipeline.
    if interaction.object_owner != robot_a:
        raise RuntimeError("Handoff cannot begin: Robot A is not the object owner")
    relative_a = relative_cube_pose(robot_a, cube)

    print("\nSTEP 5: Plan Robot A -> B handoff")
    handoff_pos, handoff_ori = timed(
        "Handoff planning", find_handoff, relative_a
    )

    print("\nSTEP 6: Coordinated handoff approach")

    a_wp, a_wq = wrist_for_cube_pose(
        handoff_pos,
        handoff_ori,
        *relative_a
    )

    # Predict the contact position at the handoff.
    contact = (
        handoff_pos
        + np.array([CUBE_SIZE / 2, 0, 0])
    )

    precontact = contact + PREHANDOFF_OFFSET

    b_wp = wrist_for_tcp(
        precontact,
        SUCTION_SIDE,
        SUCTION_TCP
    )

    target_a = calculate_ik(
        robot_a,
        a_wp,
        a_wq
    )

    target_b = calculate_ik(
        robot_b,
        b_wp,
        SUCTION_SIDE
    )

    timed(
        "Coordinated movement",
        move_both,
        target_a,
        target_b
    )

    print("\nSTEP 7: Robot B final approach")

    # Recalculate from the actual cube pose to
    # compensate for small physics tracking errors.
    actual_cube_pos = np.array(
        get_cube_pose(cube)[0]
    )

    actual_contact = (
        actual_cube_pos
        + np.array([CUBE_SIZE / 2, 0, 0])
    )

    move_tcp(
        robot_b,
        actual_contact,
        SUCTION_SIDE,
        SUCTION_TCP
    )

    print("\nSTEP 8: Transferring object")

    if not interaction.robot_b_grasp():
        raise RuntimeError("Robot B grasp failed")
    if interaction.object_owner != robot_b:
        raise RuntimeError("Robot B did not become object owner")

    simulate(30)

    relative_b = relative_cube_pose(robot_b, cube)

    print("\nSTEP 9: Robot A retreating")

    move_joints(robot_a, home_a)

    print("\nSTEP 10: Robot B retreating")

    retreat_robot_b(cube, relative_b)

    print("\nSTEP 11: Fast placement planning")

    placement = timed(
        "Placement planning",
        find_place,
        relative_b,
        cube
    )

    print("\nSTEP 12: Transporting cube")

    for target in placement["path"][:-1]:
        move_joints(robot_b, target)

    print("\nSTEP 13: Lowering cube")

    move_joints(
        robot_b,
        placement["path"][-1]
    )

    print("\nSTEP 14: Releasing cube onto MOVING Conveyor B")

    if not interaction.release_object(robot_b):
        raise RuntimeError("Robot B release failed")
    if interaction.object_owner is not None:
        raise RuntimeError("Ownership not cleared on release")

    # The simulated visual belt has no surface velocity. Explicitly register
    # the released cube as a kinematic load so it circulates with Conveyor B.
    release_pos = np.asarray(get_cube_pose(cube)[0], dtype=float)
    register_cube_on_belt_b(cube)
    simulate(120)
    carried_pos = np.asarray(get_cube_pose(cube)[0], dtype=float)
    traveled = float(np.linalg.norm(carried_pos[:2] - release_pos[:2]))
    print("Conveyor B object travel after release:", round(traveled, 4), "m", flush=True)
    if traveled < 0.08:
        raise RuntimeError("Cube was released but is not moving on Conveyor B")

    print("\nSTEP 15: Returning Robot B home")

    move_joints(robot_b, home_b)

    print("\nOBJECT TRANSFER COMPLETE")
    print(
        "Final cube position:",
        get_cube_pose(cube)[0]
    )


# ============================================================
# MAIN — ONE COMPLETE CONVEYOR A -> A -> B -> CONVEYOR B TRANSFER
# ============================================================

if not DIRECT_MODE:
    p.resetDebugVisualizerCamera(
        cameraDistance=5.6,
        cameraYaw=45,
        cameraPitch=-35,
        cameraTargetPosition=[0.0, 0.0, 0.50]
    )

print(f"Both conveyor radii: {BELT_RADIUS_X:.2f} m x {BELT_RADIUS_Y:.2f} m", flush=True)
print(f"Both conveyor angular speeds: {BELT_ANGULAR_SPEED:.2f} rad/s", flush=True)
print(f"Robot max joint velocity: {MAX_VELOCITY:.1f} rad/s", flush=True)
print("IK METHOD: OUR Jacobian damped-least-squares equation, no PyBullet IK solver", flush=True)
print("Pickup mode:", "known-good fixed intercept" if FIXED_PICKUP_MODE else
      "bounded continuous local tracking", flush=True)
print("TEST MODE: simulated fixed-constraint grasps; no verified physical finger/suction contact", flush=True)

try:
    cube = create_cube(cube_path(elapsed))
    conveyor_cube = cube
    conveyor_controls_cube = True
    print("\n=== CONVEYOR A -> ROBOT A -> ROBOT B -> CONVEYOR B ===", flush=True)

    if "--ik-self-test" in sys.argv:
        print("\nCUSTOM IK SELF-TEST (Robot A and Robot B)", flush=True)
        for test_robot in (robot_a, robot_b):
            # Pose is guaranteed reachable: construct it by forward kinematics
            # of a non-singular sample joint configuration, then solve BACK.
            test_joint_pose = np.array([0.12, 0.22, -0.08, -0.52,
                                        0.10, 0.28, -0.13])
            test_goal, test_orientation = _fk_at(
                IK_COPY[test_robot], test_joint_pose, ik_client
            )
            solution = calculate_ik(test_robot, test_goal, test_orientation)
            fk_p, fk_q = _fk_at(IK_COPY[test_robot], solution, ik_client)
            test_pos_error = np.linalg.norm(fk_p - test_goal)
            test_ori_error = orientation_error(fk_q, test_orientation)
            print(f"Robot {robot_name(test_robot)}: "
                  f"position={test_pos_error:.4f} m, "
                  f"orientation={test_ori_error:.4f} rad", flush=True)
            if test_pos_error > IK_ACCEPT_POSITION or test_ori_error > IK_ACCEPT_ORIENTATION:
                raise RuntimeError("Custom IK self-test did not converge")
        print("PASS: BOTH ROBOTS SOLVED WITH OUR OWN IK EQUATION", flush=True)
    else:
        interaction = intercept_moving_cube(cube)
        transfer_object(cube, interaction)

    if "--ik-self-test" in sys.argv:
        print("Self-test complete; no conveyor transfer executed.", flush=True)
    else:
        final_pos = np.asarray(get_cube_pose(cube)[0])
        ellipse_r = math.hypot(
            (final_pos[0] - BELT_B_CENTER[0]) / BELT_RADIUS_X,
            (final_pos[1] - BELT_B_CENTER[1]) / BELT_RADIUS_Y,
        )
        if not belt_b_controls_cube or abs(ellipse_r - 1.0) > 0.03 or abs(final_pos[2] - CUBE_Z) > 0.05:
            raise RuntimeError(
                f"Object is not traveling on Conveyor B: final={final_pos}, "
                f"ellipse radius={ellipse_r:.3f}"
            )

        print("\nPASS: COMPLETE Conveyor A -> Robot A -> Robot B -> Conveyor B transfer", flush=True)
        print("Moving object position on Conveyor B:", np.round(final_pos, 4), flush=True)
        print("\nPERFORMANCE SUMMARY", flush=True)
        for label, seconds in TIMINGS.items():
            print(f"{label}: {seconds:.3f} s total", flush=True)
except (RuntimeError, p.error) as error:
    print("\nTEST FAILED:", error, flush=True)

except KeyboardInterrupt:
    print("\nSimulation interrupted", flush=True)

finally:
    if not DIRECT_MODE and "--ik-self-test" not in sys.argv:
        print("\nSimulation remains open. Press Ctrl+C to exit.", flush=True)
        try:
            while p.isConnected(physics_client):
                step()
                time.sleep(DT)
        except KeyboardInterrupt:
            pass

    if p.isConnected(physics_client):
        p.disconnect(physics_client)
    if p.isConnected(ik_client):
        p.disconnect(ik_client)
