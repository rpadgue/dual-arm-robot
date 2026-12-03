"""Single-scene integration test: precision moving conveyor pickup + Aleks's dual-arm handoff.

Run alongside end_effectors.py and object_interaction.py:
    python dual_arm_conveyor_handoff_test.py

Optional non-graphical mode for testing:
    python dual_arm_conveyor_handoff_test.py --direct

Proven input: moving_conveyor_pickup_precision.py (single-arm pickup).
Integrated motion/planning: Aleks's standalone transfer file (submitted in chat).
Ownership: original ObjectInteraction class, one fixed constraint at a time.

The belt tiles are VISUAL-ONLY. Grasps are simulated fixed constraints, not
physical finger/suction interactions. One-object integration milestone, not
full production sorting logic. The script intentionally does not modify main.py.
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

TABLE_A_X = -1.05
TABLE_B_X = 1.05

# One object first; retain the placed object to inspect the result.
MAX_OBJECTS = 1

# Proven conveyor settings from the precision interception test.
BELT_CENTER = np.array([-1.75, 0.0])
BELT_RADIUS_X = 0.64
BELT_RADIUS_Y = 0.76
BELT_ANGULAR_SPEED = 1.10
BELT_HALF_EXTENTS = [0.72, 0.84, TABLE_HEIGHT / 2]
BELT_TILE_COUNT = 100
BELT_VISUAL_UPDATE_EVERY = 4  # 60 Hz visuals, 240 Hz object + physics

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
PREFERRED_PLACE = np.array([1.12, 0.05, CUBE_Z])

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
# CONVEYOR A + DESTINATION TABLE B
# ============================================================

# The full rectangular collision support is intentionally the same as the
# successfully tested precision-interception prototype. The circulating
# colored tiles are visual-only and move along the oval.
platform_collision = p.createCollisionShape(
    p.GEOM_BOX, halfExtents=BELT_HALF_EXTENTS
)
platform_visual = p.createVisualShape(
    p.GEOM_BOX, halfExtents=BELT_HALF_EXTENTS,
    rgbaColor=[0.15, 0.40, 0.70, 1]
)
platform_a = p.createMultiBody(
    baseMass=0,
    baseCollisionShapeIndex=platform_collision,
    baseVisualShapeIndex=platform_visual,
    basePosition=[BELT_CENTER[0], BELT_CENTER[1], TABLE_HEIGHT / 2]
)

belt_tiles = []
for i in range(BELT_TILE_COUNT):
    tile_visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[0.035, 0.028, 0.006],
        rgbaColor=([0.08, 0.13, 0.18, 1] if i % 2
                   else [0.92, 0.72, 0.18, 1])
    )
    belt_tiles.append(p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=tile_visual,
        basePosition=[BELT_CENTER[0], BELT_CENTER[1], TABLE_HEIGHT + 0.008]
    ))


def create_table(x, color):
    half = [0.175, 0.20, TABLE_HEIGHT / 2]
    collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
    visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
    return p.createMultiBody(
        baseMass=0, baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual, basePosition=[x, 0, TABLE_HEIGHT / 2]
    )


table_b = create_table(TABLE_B_X, [0.2, 0.8, 0.45, 1])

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
# PHYSICS HELPERS — BELT ADVANCES THROUGHOUT ALL HANDOFF MOTIONS
# ============================================================

elapsed = 0.0
step_counter = 0
conveyor_cube = None
conveyor_controls_cube = False


def cube_path(t):
    phase = BELT_ANGULAR_SPEED * t
    return np.array([
        BELT_CENTER[0] + BELT_RADIUS_X * math.cos(phase),
        BELT_CENTER[1] + BELT_RADIUS_Y * math.sin(phase),
        CUBE_Z
    ])


def step():
    global elapsed, step_counter
    # Move visual tiles at 60 Hz, without slowing the 240 Hz collision / cube updates.
    if step_counter % BELT_VISUAL_UPDATE_EVERY == 0:
        for i, tile in enumerate(belt_tiles):
            phase = (BELT_ANGULAR_SPEED * elapsed
                     + 2 * math.pi * i / BELT_TILE_COUNT)
            x = BELT_CENTER[0] + BELT_RADIUS_X * math.cos(phase)
            y = BELT_CENTER[1] + BELT_RADIUS_Y * math.sin(phase)
            tangent = math.atan2(BELT_RADIUS_Y * math.cos(phase),
                                 -BELT_RADIUS_X * math.sin(phase))
            p.resetBasePositionAndOrientation(
                tile, [x, y, TABLE_HEIGHT + 0.008],
                p.getQuaternionFromEuler([0, 0, tangent])
            )

    # The belt controls the cube ONLY until ObjectInteraction attaches it.
    # Afterward, fixed constraints and gravity must control the cube, never
    # another resetBasePositionAndOrientation call.
    if conveyor_controls_cube and conveyor_cube is not None:
        p.resetBasePositionAndOrientation(
            conveyor_cube, cube_path(elapsed).tolist(), [0, 0, 0, 1]
        )
        p.resetBaseVelocity(conveyor_cube, [0, 0, 0], [0, 0, 0])

    p.stepSimulation()
    elapsed += DT
    step_counter += 1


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
    ("Table B", TABLE_B_X, [0.175, 0.20, TABLE_HEIGHT / 2]),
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


def calculate_ik(
    robot,
    position,
    orientation,
    reference=None,
    quick=False
):

    position = np.array(position, dtype=float)
    current = get_joints(robot)

    if reference is None:
        reference = current

    reference = np.array(reference, dtype=float)

    ghost = IK_COPY[robot]
    lower, upper = get_limits(robot)
    ranges = upper - lower

    seeds = [
        reference,
        current,
    ]

    if not quick:
        seeds += IK_SEED_CACHE[robot_name(robot)][:3]
        seeds += [
            np.zeros(7),
            np.array([0, 0.3, 0, -1, 0, 0.5, 0]),
            np.array([0, -0.3, 0, -1, 0, 0.5, 0])
        ]

    best = None
    best_score = float("inf")

    for seed in seeds:

        seed = np.clip(seed, lower, upper)
        set_ghost_joints(ghost, seed)

        result = p.calculateInverseKinematics(
            bodyUniqueId=ghost,
            endEffectorLinkIndex=END_LINK,
            targetPosition=position.tolist(),
            targetOrientation=list(orientation),
            lowerLimits=lower.tolist(),
            upperLimits=upper.tolist(),
            jointRanges=ranges.tolist(),
            restPoses=seed.tolist(),
            maxNumIterations=120 if quick else 150,
            residualThreshold=1e-4,
            physicsClientId=ik_client
        )

        angles = np.array(result[:7], dtype=float)

        if not np.all(np.isfinite(angles)):
            continue

        if np.any(angles < lower - 1e-4):
            continue

        if np.any(angles > upper + 1e-4):
            continue

        pos_error, ori_error = validate_fk(
            ghost,
            angles,
            position,
            orientation
        )

        if pos_error > 0.03 or ori_error > 0.20:
            continue

        score = (
            np.linalg.norm(angles - reference)
            + 2 * pos_error
            + ori_error
        )

        if score < best_score:
            best = angles.copy()
            best_score = score

    if best is None:
        raise RuntimeError(
            f"Robot {robot_name(robot)}: "
            f"No valid IK for {np.round(position, 4)}"
        )

    remember_ik(robot, best)

    return best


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
        ("Table B", TABLE_B_X, 0.175, 0.20),
    ]:
        overlap = (
            abs(cube_position[0] - x) < half_x + CUBE_SIZE / 2
            and abs(cube_position[1]) < half_y + CUBE_SIZE / 2
        )

        if not overlap:
            continue

        required = TABLE_HEIGHT + CUBE_CLEARANCE

        if name == "Table B" and allow_table_b_contact:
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
    # Use the exact simple one-seed controller that succeeded in the
    # moving_conveyor_pickup_precision.py test, rather than expensive IK search.
    wrist = wrist_for_tcp(target_tcp, DOWN, GRIPPER_TCP)
    lower, upper = get_limits(robot_a)
    current = get_joints(robot_a)
    candidate = np.asarray(p.calculateInverseKinematics(
        robot_a, END_LINK, wrist.tolist(), targetOrientation=DOWN,
        lowerLimits=lower.tolist(), upperLimits=upper.tolist(),
        jointRanges=(upper - lower).tolist(), restPoses=current.tolist(),
        maxNumIterations=40, residualThreshold=1e-3
    )[:JOINT_COUNT], dtype=float)
    if not np.all(np.isfinite(candidate)):
        raise RuntimeError("Robot A precision IK returned a nonfinite joint")
    candidate = np.clip(candidate, lower, upper)
    candidate = current + np.clip(
        candidate - current,
        -MAX_PICKUP_JOINT_CHANGE_PER_STEP,
        MAX_PICKUP_JOINT_CHANGE_PER_STEP
    )
    command_joints(robot_a, candidate)


def intercept_moving_cube(cube):
    global conveyor_controls_cube

    interaction = ObjectInteraction(robot_a, robot_b, cube)
    hover = PICKUP + np.array([0, 0, 0.18])

    print("\nSTEP 1: Preposition Robot A above conveyor pickup point", np.round(hover, 3), flush=True)
    for _ in range(round(PREPOSITION_TIME / DT)):
        command_precision_tcp(hover)
        step()
    hover_error = float(np.linalg.norm(robot_a_tcp_pose() - hover))
    print(f"Hover TCP error: {hover_error:.4f} m", flush=True)

    print("STEP 2: Lower Robot A to fixed intercept point", np.round(PICKUP, 3), flush=True)
    n = round(1.4 / DT)
    for k in range(n):
        u = (k + 1) / n
        command_precision_tcp(hover + (PICKUP - hover) * u)
        step()
    for _ in range(round(0.4 / DT)):
        command_precision_tcp(PICKUP)
        step()
    pickup_error = float(np.linalg.norm(robot_a_tcp_pose() - PICKUP))
    print(f"Fixed pickup TCP error: {pickup_error:.4f} m", flush=True)
    if pickup_error > 0.025:
        raise RuntimeError("Robot A cannot hold fixed pickup point accurately")

    print("STEP 3: Wait for closest conveyor pass and attach with ObjectInteraction", flush=True)
    away = False
    previous_phase = None
    best_error = float('inf')
    caught = False

    for _ in range(round((2 * math.pi / BELT_ANGULAR_SPEED + 1.0) / DT)):
        command_precision_tcp(PICKUP)
        step()
        actual_cube_pos = np.array(get_cube_pose(cube)[0])
        error = float(np.linalg.norm(robot_a_tcp_pose() - actual_cube_pos))
        phase = (BELT_ANGULAR_SPEED * (elapsed - DT) + math.pi) % (2 * math.pi) - math.pi
        if error > 0.20:
            away = True
        best_error = min(best_error, error)
        crossed_pickup = (previous_phase is not None and
                          previous_phase < 0 <= phase and
                          abs(previous_phase) < 0.15)
        if away and crossed_pickup:
            print(f"Closest-pass error: {error:.4f} m at phase {phase:.4f} rad", flush=True)
            if error <= CONTACT_TOLERANCE:
                if not interaction.robot_a_grasp():
                    raise RuntimeError("ObjectInteraction rejected Robot A pickup")
                # Stop kinematically moving the cube BEFORE the next simulation tick.
                conveyor_controls_cube = False
                p.resetBaseVelocity(cube, [0, 0, 0], [0, 0, 0])
                print("Cube ownership: Robot A; belt continues rotating", flush=True)
                caught = True
                if error > PRECISION_GOAL:
                    print(f"WARNING: pickup passed but missed {PRECISION_GOAL:.3f} m precision goal", flush=True)
                break
            print("Missed the precise pass; waiting for another revolution", flush=True)
        previous_phase = phase

    if not caught:
        raise RuntimeError(f"Precision intercept unsuccessful; best TCP error {best_error:.4f} m")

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
    print("PASS: Precision moving-conveyor pickup and lift", flush=True)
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

    preferred = [
        PREFERRED_PLACE,
        np.array([1.12, -0.05, CUBE_Z]),
        np.array([1.06, 0.05, CUBE_Z]),
        np.array([1.06, -0.05, CUBE_Z]),
        np.array([1.00, 0.05, CUBE_Z]),
        np.array([1.12, 0.00, CUBE_Z]),
    ]

    fallback = [
        np.array([x, y, CUBE_Z])
        for x in [0.94, 1.00, 1.06, 1.12]
        for y in [0, -0.05, 0.05]
    ]

    result = []
    seen = set()

    for position in preferred + fallback:

        key = tuple(np.round(position, 4))

        if key not in seen:
            seen.add(key)
            result.append(position)

    return result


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

    print("\nSTEP 14: Releasing cube")

    if not interaction.release_object(robot_b):
        raise RuntimeError("Robot B release failed")
    if interaction.object_owner is not None:
        raise RuntimeError("Ownership not cleared on release")

    simulate(120)

    print("\nSTEP 15: Returning Robot B home")

    move_joints(robot_b, home_b)

    print("\nOBJECT TRANSFER COMPLETE")
    print(
        "Final cube position:",
        get_cube_pose(cube)[0]
    )


# ============================================================
# MAIN — ONE COMPLETE CONVEYOR -> A -> B -> TABLE B TRANSFER
# ============================================================

if not DIRECT_MODE:
    p.resetDebugVisualizerCamera(
        cameraDistance=4.2,
        cameraYaw=45,
        cameraPitch=-35,
        cameraTargetPosition=[-0.3, 0.0, 0.50]
    )

print(f"Belt radii: {BELT_RADIUS_X:.2f} m x {BELT_RADIUS_Y:.2f} m", flush=True)
print(f"Belt angular speed: {BELT_ANGULAR_SPEED:.2f} rad/s", flush=True)
print(f"Robot max joint velocity: {MAX_VELOCITY:.1f} rad/s", flush=True)
print("TEST MODE: simulated fixed-constraint grasps; no verified physical finger/suction contact", flush=True)

try:
    cube = create_cube(cube_path(elapsed))
    conveyor_cube = cube
    conveyor_controls_cube = True
    print("\n=== MOVING CONVEYOR -> ROBOT A -> ROBOT B -> DESTINATION ===", flush=True)

    interaction = intercept_moving_cube(cube)
    transfer_object(cube, interaction)

    final_pos = np.asarray(get_cube_pose(cube)[0])
    on_b = (abs(final_pos[0] - TABLE_B_X) <= 0.24 and
            abs(final_pos[1]) <= 0.27 and
            TABLE_HEIGHT <= final_pos[2] <= TABLE_HEIGHT + 0.25)
    if not on_b:
        raise RuntimeError(
            f"Release completed but object is not within Table B bounds: {final_pos}"
        )

    print("\nPASS: COMPLETE conveyor -> Robot A -> Robot B -> Table B transfer", flush=True)
    print("Final cube position:", np.round(final_pos, 4), flush=True)
    print("\nPERFORMANCE SUMMARY", flush=True)
    for label, seconds in TIMINGS.items():
        print(f"{label}: {seconds:.3f} s total", flush=True)

except (RuntimeError, p.error) as error:
    print("\nTEST FAILED:", error, flush=True)

except KeyboardInterrupt:
    print("\nSimulation interrupted", flush=True)

finally:
    if not DIRECT_MODE:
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
