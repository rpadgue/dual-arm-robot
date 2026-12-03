"""SUBMISSION: four-object, one-way dual-KUKA conveyor handoff (uniform spacing).

Robot A (two-finger gripper) intercepts the first reachable moving cube or
cylinder on Conveyor A, hands it to Robot B (suction), then immediately starts
its next pickup while B places the previous object on Conveyor B.

Robot B waits HIGH until a safe gap arrives at its reachable inner-edge
placement point. It then lowers to a validated fixed destination pose, makes a
short conveyor-matched follow-through, checks spacing/upright orientation and
releases. There is no full-belt slot pursuit or low-height retry loop.
Once all four transfers finish, the kinematic destination belt smoothly corrects
small spacing errors so the loads circulate 90 degrees apart.
NO reverse handoff, NO yellow visual slot marker, NO repeated cycling.

Requirements (in the same project folder): end_effectors.py,
object_interaction.py, numpy, pybullet, pybullet_data.

Usage:
  python3 dual_arm_conveyor_submission_even_spacing.py
  python3 dual_arm_conveyor_submission_even_spacing.py --side-camera
  python3 dual_arm_conveyor_submission_even_spacing.py --overhead
  python3 dual_arm_conveyor_submission_even_spacing.py --single
  python3 dual_arm_conveyor_submission_even_spacing.py --direct

Live camera switching (focus the PyBullet window, then press a key):
  1 = full-system perspective     2 = Robot A pickup, low side view
  3 = close handoff               4 = Robot B placement, low side view
  5 = overhead                    C = cycle through all five views
The camera can also be rotated or zoomed manually with the mouse.

Simulation limitations: Conveyor surfaces are animated visual tiles;
loads follow kinematic ellipse trajectories, while robot grasps use fixed
constraints. This is not a physical friction-driven conveyor/grip test.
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

print("[STARTUP] Final dual-conveyor transfer simulation starting", flush=True)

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

# The previously demonstrated four-shape sequence. Do not change the tested
# controller speed or belt speed below to accommodate extra objects.
OBJECT_SEQUENCE = ["cube", "cylinder", "cube", "cylinder"]
CYLINDER_RADIUS = 0.05
CYLINDER_HEIGHT = 0.10
MAX_OBJECTS = 1 if "--single" in sys.argv else len(OBJECT_SEQUENCE)
OBJECT_SEPARATION = 0.16  # minimum center-to-center spacing on Conveyor B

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

# After release, the destination belt takes over each object's pose using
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
# Your successful run found the first cube's valid placement on candidate 130.
# Decode that fallback candidate (position 0, orientation 27, height 0.12 m)
# and test it FIRST, saving the expensive 30-second exhaustive search.
# This is only a search HINT: IK and collision safety are always rechecked.
PLACEMENT_HINTS = {
    "cube": {
        "position": PREFERRED_PLACE.copy(),
        "orientation": PLACE_ORIENTATIONS[27],
        "height": 0.12,
    },
}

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
# LIVE CAMERA PRESETS — GUI ONLY; DO NOT MODIFY ROBOT MOTION
# ============================================================

CAMERA_PRESETS = {
    "1": ("Full-system perspective", dict(
        cameraDistance=5.1, cameraYaw=45, cameraPitch=-32,
        cameraTargetPosition=[0.0, 0.0, 0.45])),
    "2": ("Robot A pickup — low side", dict(
        cameraDistance=3.5, cameraYaw=90, cameraPitch=-15,
        cameraTargetPosition=[-1.0, 0.0, 0.55])),
    "3": ("Robot-to-robot handoff — close", dict(
        cameraDistance=2.9, cameraYaw=45, cameraPitch=-22,
        cameraTargetPosition=[0.0, 0.0, 0.72])),
    "4": ("Robot B placement — low side", dict(
        cameraDistance=3.5, cameraYaw=-90, cameraPitch=-15,
        cameraTargetPosition=[1.0, 0.0, 0.55])),
    "5": ("Directly overhead — both conveyors", dict(
        cameraDistance=5.0, cameraYaw=0, cameraPitch=-89.9,
        cameraTargetPosition=[0.0, 0.0, 0.30])),
}
CAMERA_KEYS = tuple(CAMERA_PRESETS)
CURRENT_CAMERA = "1"


def switch_camera(view_key):
    """Change only the GUI viewpoint; the conveyor and arms keep moving."""
    global CURRENT_CAMERA
    if DIRECT_MODE or view_key not in CAMERA_PRESETS:
        return
    label, settings = CAMERA_PRESETS[view_key]
    p.resetDebugVisualizerCamera(physicsClientId=physics_client, **settings)
    CURRENT_CAMERA = view_key
    print(f"[CAMERA] {view_key}: {label}", flush=True)


def poll_camera_controls():
    """Read one-shot GUI key presses without disrupting simulation steps."""
    if DIRECT_MODE:
        return
    keys = p.getKeyboardEvents(physicsClientId=physics_client)
    for view_key in CAMERA_KEYS:
        if keys.get(ord(view_key), 0) & p.KEY_WAS_TRIGGERED:
            switch_camera(view_key)
            return
    if ((keys.get(ord("c"), 0) | keys.get(ord("C"), 0))
            & p.KEY_WAS_TRIGGERED):
        next_view = CAMERA_KEYS[(CAMERA_KEYS.index(CURRENT_CAMERA) + 1)
                                % len(CAMERA_KEYS)]
        switch_camera(next_view)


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
SOURCE_LOADS = {}       # body_id -> {phase_offset, type}
DESTINATION_LOADS = []  # [{body, phase_offset, orientation, type}, ...]
ACTIVE_PICKUP = None
READY_PICKUP = None
PICKUP_FAILURE = None
PICKUP_COMPLETION_COUNT = 0


def ellipse_path(center, phase, height=CUBE_Z):
    return np.array([
        center[0] + BELT_RADIUS_X * math.cos(phase),
        center[1] + BELT_RADIUS_Y * math.sin(phase),
        height,
    ])


def source_path(t, phase_offset=0.0):
    return ellipse_path(BELT_CENTER, BELT_ANGULAR_SPEED * t + phase_offset)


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
    """Advance pickup, visual conveyors, kinematic loads, and physics together."""
    global elapsed, step_counter, ACTIVE_PICKUP, READY_PICKUP
    global PICKUP_FAILURE, PICKUP_COMPLETION_COUNT
    # Poll at 60 Hz, including during long motor moves and end-of-demo review.
    if not DIRECT_MODE and step_counter % BELT_VISUAL_UPDATE_EVERY == 0:
        poll_camera_controls()
    if ACTIVE_PICKUP is not None:
        try:
            next(ACTIVE_PICKUP)
        except StopIteration as finished:
            READY_PICKUP = finished.value
            ACTIVE_PICKUP = None
            PICKUP_COMPLETION_COUNT += 1
        except (RuntimeError, p.error) as error:
            PICKUP_FAILURE = error
            ACTIVE_PICKUP = None
            raise
    if step_counter % BELT_VISUAL_UPDATE_EVERY == 0:
        update_tiles(tiles_a, BELT_CENTER, elapsed)
        update_tiles(tiles_b, BELT_B_CENTER, elapsed)

    for body, load in SOURCE_LOADS.items():
        target = source_path(elapsed, load["phase_offset"])
        p.resetBasePositionAndOrientation(
            body, target.tolist(), load.get("orientation", [0, 0, 0, 1]))
        p.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0])

    for load in DESTINATION_LOADS:
        phase = BELT_ANGULAR_SPEED * elapsed + load["phase_offset"]
        target = ellipse_path(BELT_B_CENTER, phase)
        p.resetBasePositionAndOrientation(
            load["body"], target.tolist(), load["orientation"])
        p.resetBaseVelocity(load["body"], [0, 0, 0], [0, 0, 0])

    # No visual placement markers are created.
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

        # The previous build stopped stepping physics for up to ~12 seconds
        # while searching cube placement IK, making "async" Robot A appear
        # frozen after handoff. Keep the OTHER robot's pickup generator truly
        # progressing during IK search, without changing speed limits.
        # Background pickup uses PyBullet's direct one-seed IK, so it does not
        # recursively invoke this expensive planning function.
        if ACTIVE_PICKUP is not None:
            step()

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

def object_vertical_half_extent(object_type, orientation):
    matrix = np.array(p.getMatrixFromQuaternion(orientation)).reshape(3, 3)
    if object_type == "cube":
        return float(CUBE_SIZE / 2 * np.sum(np.abs(matrix[2, :])))
    if object_type == "cylinder":
        axis_z = abs(float(matrix[2, 2]))
        return (CYLINDER_HEIGHT / 2 * axis_z +
                CYLINDER_RADIUS * math.sqrt(max(0.0, 1 - axis_z * axis_z)))
    raise ValueError(f"Unknown object shape: {object_type}")


def object_horizontal_radius(object_type):
    if object_type == "cube":
        # Match the tested single-cube platform-overlap planner exactly.
        return CUBE_SIZE / 2
    if object_type == "cylinder":
        return math.hypot(CYLINDER_RADIUS, CYLINDER_HEIGHT / 2)
    raise ValueError(f"Unknown object shape: {object_type}")


def object_is_upright(object_type, orientation, tolerance=0.16):
    matrix = np.array(p.getMatrixFromQuaternion(orientation)).reshape(3, 3)
    if object_type == "cylinder":
        return abs(float(matrix[2, 2])) >= math.cos(tolerance)
    return max(abs(float(x)) for x in matrix[2, :]) >= math.cos(tolerance)


def placement_orientations(object_type):
    if object_type == "cube":
        # Preserve the exact previously working cube search and its order.
        return PLACE_ORIENTATIONS
    # Only upright cylinders: no sideways placement onto the second belt.
    return [p.getQuaternionFromEuler([roll, 0, yaw])
            for roll in (0, math.pi)
            for yaw in (0, math.pi / 2, math.pi, 3 * math.pi / 2)]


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
    allow_table_b_contact=False,
    object_type="cube",
    allow_table_a_contact=False,
):

    cube_bottom = (
        cube_position[2]
        - object_vertical_half_extent(object_type, cube_orientation)
    )

    for name, x, half_x, half_y in [
        ("Conveyor A", BELT_CENTER[0], BELT_HALF_EXTENTS[0], BELT_HALF_EXTENTS[1]),
        ("Conveyor B", BELT_B_CENTER[0], BELT_HALF_EXTENTS[0], BELT_HALF_EXTENTS[1]),
    ]:
        overlap = (
            abs(cube_position[0] - x) < half_x + object_horizontal_radius(object_type)
            and abs(cube_position[1]) < half_y + object_horizontal_radius(object_type)
        )

        if not overlap:
            continue

        required = TABLE_HEIGHT + CUBE_CLEARANCE

        if ((name == "Conveyor B" and allow_table_b_contact) or
                (name == "Conveyor A" and allow_table_a_contact)):
            required = TABLE_HEIGHT - PLACEMENT_CONTACT_TOLERANCE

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
    allow_table_b_contact=False,
    object_type="cube",
    allow_table_a_contact=False,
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
            allow_table_b_contact,
            object_type=object_type,
            allow_table_a_contact=allow_table_a_contact,
        )

        if not valid:
            return False, reason, distance

    return True, None, None


def validate_joint_path(
    robot,
    start,
    target,
    relative_b=None,
    allow_final_contact=False,
    object_type="cube",
    allow_table_a_contact=False,
):

    start = np.array(start)
    target = np.array(target)

    for t in np.linspace(0, 1, TRAJECTORY_SAMPLES):

        joints = start + quintic(t) * (target - start)

        valid, reason, distance = configuration_valid(
            robot,
            joints,
            relative_b=relative_b,
            allow_table_b_contact=allow_final_contact,
            object_type=object_type,
            allow_table_a_contact=allow_table_a_contact,
        )

        if not valid:
            return False, reason, distance

    return True, None, None


def robots_separated(joints_a, joints_b, clearance=ROBOT_ROBOT_CLEARANCE):

    set_ghost_joints(ik_robot_a, joints_a)
    set_ghost_joints(ik_robot_b, joints_b)

    contacts = p.getClosestPoints(
        ik_robot_a,
        ik_robot_b,
        distance=clearance,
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
# CREATE CUBES AND CYLINDERS ON THE MOVING BELT
# ============================================================

def create_object(object_type, position):
    if object_type == "cube":
        collision = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[CUBE_SIZE / 2] * 3
        )
        visual = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[CUBE_SIZE / 2] * 3,
            rgbaColor=[0.95, 0.20, 0.15, 1]
        )
    elif object_type == "cylinder":
        collision = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=CYLINDER_RADIUS, height=CYLINDER_HEIGHT
        )
        visual = p.createVisualShape(
            p.GEOM_CYLINDER, radius=CYLINDER_RADIUS, length=CYLINDER_HEIGHT,
            rgbaColor=[0.95, 0.72, 0.12, 1]
        )
    else:
        raise ValueError(f"Unsupported shape {object_type}")
    body = p.createMultiBody(
        baseMass=0.2,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=list(position),
    )
    p.changeDynamics(body, -1, lateralFriction=1.2, spinningFriction=0.05,
                     rollingFriction=0.01, restitution=0.0)
    # Preserve the simulation's tested fixed-constraint interaction model.
    for robot_or_tool in (robot_a, robot_b, gripper_a, suction_b):
        for link in range(-1, p.getNumJoints(robot_or_tool)):
            p.setCollisionFilterPair(robot_or_tool, body, link, -1, 0)
    return body


PICKUP = np.array([
    BELT_CENTER[0] + BELT_RADIUS_X,
    BELT_CENTER[1],
    CUBE_Z
])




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




# ============================================================
# HANDOFF PLANNING
# ============================================================

def find_handoff(relative_a, object_type="cube"):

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

    if object_type == "cylinder":
        # Rotate cylinder axis horizontally along X so Robot B makes a true
        # end-cap handoff (rather than suction from the curved side wall).
        orientations = HANDOFF_ORIENTATIONS[2:] + [
            p.getQuaternionFromEuler([math.pi, math.pi / 2, 0]),
            p.getQuaternionFromEuler([math.pi, -math.pi / 2, 0]),
        ]
    else:
        orientations = HANDOFF_ORIENTATIONS  # exact original cube behavior

    for position in positions:

        for orientation in orientations:
            if object_type == "cylinder":
                cylinder_axis = p.rotateVector(orientation, [0, 0, 1])
                if abs(cylinder_axis[0]) < 0.98:
                    continue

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
    object_type="cube",
    quick=True,
):

    # Do not plan a placement whose moving-slot entry is outside the
    # receiver's reachable inner-edge approach envelope.
    if not moving_slot_entry("B", position)[2]:
        rejection_counts["moving-slot entry out of reach"] += 1
        return None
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
        allow_table_b_contact=True,
        object_type=object_type,
    )

    if not final_ok:
        rejection_counts["destination: " + reason] += 1
        return None

    lowering_ok, reason, _ = validate_joint_path(
        robot_b,
        above_joints,
        place_joints,
        relative_b=relative_b,
        allow_final_contact=True,
        object_type=object_type,
    )

    if not lowering_ok:
        rejection_counts["lowering: " + reason] += 1
        return None

    transport_ok, reason, _ = validate_joint_path(
        robot_b,
        current_joints,
        above_joints,
        relative_b=relative_b,
        object_type=object_type,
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
            relative_b=relative_b,
            object_type=object_type,
        )

        if not first_ok:
            continue

        second_ok, _, _ = validate_joint_path(
            robot_b,
            waypoint_joints,
            above_joints,
            relative_b=relative_b,
            object_type=object_type,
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


def find_place(relative_b, cube, object_type="cube"):

    print("Searching for placement (fast progressive mode)...")

    start_time = time.perf_counter()

    current_joints = get_joints(robot_b)
    current_cube_pos, current_cube_ori = get_cube_pose(cube)

    current_cube_pos = np.array(current_cube_pos)

    positions = placement_positions()
    orientations = placement_orientations(object_type)
    if object_type == "cylinder":
        # Prefer upright placements that leave the suction tool pointing
        # downward, as in the original four-object implementation. This
        # also tests the easiest end-cap attachment orientations first.
        def suction_down_score(object_orientation):
            _, wrist_q = wrist_for_cube_pose(
                PREFERRED_PLACE, object_orientation, *relative_b
            )
            axis = p.rotateVector(wrist_q, [0, 0, 1])
            return -float(axis[2])
        orientations = sorted(orientations, key=suction_down_score, reverse=True)
        overhead_options = [q for q in orientations
                            if suction_down_score(q) > 0.94]
        if overhead_options:
            orientations = overhead_options

    rejection_counts = Counter()
    checked = 0

    # Prefer the already-proven cube orientation and any in-run pose hint.
    # Always recalculate IK and rerun collision checks with this actual load.
    # The multi-seed recheck avoids an unnecessary 130-candidate fallback
    # when a fast one-seed IK search happens to miss the known-good posture.
    if object_type in PLACEMENT_HINTS:
        hint = PLACEMENT_HINTS[object_type]
        for quick_mode in (True, False):
            checked += 1
            result = try_placement(
                hint["position"], hint["orientation"], hint["height"],
                relative_b, current_joints, current_cube_pos, current_cube_ori,
                rejection_counts, object_type=object_type, quick=quick_mode,
            )
            if result is not None:
                print("REVALIDATED SHAPE PLACEMENT HINT "
                      f"({'quick' if quick_mode else 'multi-seed'})", flush=True)
                return result

    # First pass: preferred locations and a small
    # orientation set, with the shortest approach.
    fast_positions = positions[:4]
    fast_orientations = orientations[:12]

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
                object_type=object_type,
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

                PLACEMENT_HINTS[object_type] = {
                    "position": result["position"].copy(),
                    "orientation": result["orientation"],
                    "height": result["height"],
                }
                return result

    # Fallback: all positions, orientations, and heights.
    print("Fast search failed; expanding search...")

    for position in positions:

        for orientation in orientations:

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
                    object_type=object_type,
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

                    PLACEMENT_HINTS[object_type] = {
                        "position": result["position"].copy(),
                        "orientation": result["orientation"],
                        "height": result["height"],
                    }
                    return result

    if PRINT_COLLISION_SUMMARY:

        print("\nPATH REJECTION SUMMARY")

        for reason, count in rejection_counts.most_common():
            print(f"{reason}: {count}")

    raise RuntimeError(
        "No validated placement path found"
    )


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





# These speeds deliberately match the successful four-object implementation.
# Do not lower belt velocity or joint velocity to make scheduling easier.
FOLLOW_RETRACT_SECONDS = 0.18
# The receiver holds high until a moving FREE GAP is predicted to arrive at
# its collision-validated INNER EDGE position. No moving-slot chase at belt
# level, and no speed changes to the proven pickup or handoff controllers.
PLACEMENT_HIGH_HOVER = 0.24        # preferred cube clearance above belt
PLACEMENT_MIN_HOVER = 0.16
PLACEMENT_GATE_WINDOW_X = 0.145  # existing validated place candidate envelope
PLACEMENT_GATE_WINDOW_Y = 0.44
PLACEMENT_DESCENT_SECONDS = 0.50   # existing 3.5 rad/s speed limit still applies
# Predict from actual object positions at several nearby arrival times.
PLACEMENT_MIN_HOLD_SECONDS = 0.42
PLACEMENT_SLOT_CLEARANCE = 0.38  # minimum planning gap at predicted arrival
PLACEMENT_RELEASE_SPACING = 0.25  # actual gap required BEFORE release
PLACEMENT_SETTLE_ESTIMATE = 0.26  # motor settling forecast within its 0.5-s cap
PLACEMENT_MAX_RETRIES = 2  # limited recovery; never chase a missed virtual slot
PLACEMENT_GAP_SAMPLE = 0.025    # search future belt times at 25-ms intervals
PLACEMENT_ARRIVAL_MARGIN = 0.30 # accommodate uncertain motor settling (seconds)
PLACEMENT_STABILIZE_SECONDS = 0.12
PLACEMENT_SHORT_FOLLOW_SECONDS = 0.08
PLACEMENT_MAX_CORRECTION_SECONDS = 0.20
PICKUP_HOVER_HEIGHT = 0.14
PICKUP_APPROACH_Y = 0.40
PICKUP_DESCENT_FINISH_Y = 0.035
PICKUP_MAX_WAIT_LAPS = 4
DIRECTIONAL_COUNTS = defaultdict(int)


def loads_on_belt(belt):
    if belt == "A":
        return [dict(body=body, **info) for body, info in SOURCE_LOADS.items()]
    return list(DESTINATION_LOADS)


def belt_center(belt):
    return BELT_CENTER if belt == "A" else BELT_B_CENTER


def inner_pickup(belt):
    # The two pickup points face the robots in the center of the scene.
    return np.array([
        belt_center(belt)[0] + (BELT_RADIUS_X if belt == "A" else -BELT_RADIUS_X),
        0.0, CUBE_Z,
    ])


def unbind_load(belt, body):
    if belt == "A":
        old = SOURCE_LOADS.pop(body, None)
        if old is None:
            raise RuntimeError(f"Object {body} was not on Conveyor A")
    else:
        for i, old in enumerate(DESTINATION_LOADS):
            if old["body"] == body:
                del DESTINATION_LOADS[i]
                break
        else:
            raise RuntimeError(f"Object {body} was not on Conveyor B")


def belt_spacing(belt, candidate_position, seconds_ahead=0.0):
    loads = loads_on_belt(belt)
    if not loads:
        return float("inf")
    center = belt_center(belt)
    return min(
        float(np.linalg.norm(
            ellipse_path(center, BELT_ANGULAR_SPEED * (elapsed + seconds_ahead)
                         + load["phase_offset"])[:2] - np.asarray(candidate_position)[:2]
        )) for load in loads
    )




def register_load(belt, body, object_type, planned_upright=None, release_pose=None):
    """Verify and register a truly separated object on the ellipse.

    Contact checks happen BEFORE release. This also performs a defensive final
    check in case the state changes between the last control tick and detach.
    """
    if belt != "B":
        raise RuntimeError("This final project transfers objects A -> B only")
    # A captured pose is used after detach to avoid a one-step physics change
    # from affecting the validated belt alignment and spacing.
    position, measured_orientation = (release_pose if release_pose is not None
                                      else p.getBasePositionAndOrientation(body))
    center = BELT_B_CENTER
    dx = (position[0] - center[0]) / BELT_RADIUS_X
    dy = (position[1] - center[1]) / BELT_RADIUS_Y
    phase = math.atan2(dy, dx)
    track = ellipse_path(center, phase)
    alignment = float(np.linalg.norm(np.asarray(position) - track))
    if alignment > MAX_DESTINATION_SNAP:
        raise RuntimeError(
            f"{object_type} release misaligned with Conveyor B: "
            f"{alignment:.4f} m (max {MAX_DESTINATION_SNAP:.3f})")
    spacing = belt_spacing("B", track)
    if spacing < OBJECT_SEPARATION:
        raise RuntimeError(
            f"Conveyor B release overlaps existing object ({spacing:.3f} m)")
    upright = (list(planned_upright) if planned_upright is not None
               else measured_orientation)
    if not object_is_upright(object_type, upright):
        raise RuntimeError(f"Planned {object_type} orientation is not upright")
    for old in DESTINATION_LOADS:
        p.setCollisionFilterPair(body, old["body"], -1, -1, 0)
    # Belts are kinematic. Align the released shape to the actual belt center
    # line, correcting only the already-validated small motor-tracking error.
    p.resetBasePositionAndOrientation(body, track.tolist(), upright)
    p.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0])
    DESTINATION_LOADS.append({
        "body": body, "type": object_type,
        "phase_offset": phase - BELT_ANGULAR_SPEED * elapsed,
        "orientation": upright,
    })
    print(f"[BELT B] PLACED {object_type} #{body}: "
          f"{len(DESTINATION_LOADS)}/{MAX_OBJECTS} loads, "
          f"track error {alignment*1000:.1f} mm, "
          f"minimum spacing {spacing:.3f} m, upright=YES", flush=True)


def command_realtime_tcp(robot, tcp, orientation, tcp_offset):
    """The same one-seed, speed-capped controller used by the proven A pickup."""
    if robot == robot_a and np.allclose(orientation, DOWN) and np.allclose(tcp_offset, GRIPPER_TCP):
        command_precision_tcp(tcp)
        return
    wrist = wrist_for_tcp(tcp, orientation, tcp_offset)
    lower, upper = get_limits(robot)
    current = get_joints(robot)
    solution = np.asarray(p.calculateInverseKinematics(
        robot, END_LINK, wrist.tolist(), targetOrientation=orientation,
        lowerLimits=lower.tolist(), upperLimits=upper.tolist(),
        jointRanges=(upper - lower).tolist(), restPoses=current.tolist(),
        maxNumIterations=40, residualThreshold=1e-3
    )[:JOINT_COUNT], dtype=float)
    if not np.all(np.isfinite(solution)):
        raise RuntimeError(f"Robot {robot_name(robot)} realtime IK gave nonfinite joints")
    solution = np.clip(solution, lower, upper)
    target = current + np.clip(solution - current,
                               -MAX_PICKUP_JOINT_CHANGE_PER_STEP,
                               MAX_PICKUP_JOINT_CHANGE_PER_STEP)
    command_joints(robot, target)


def actual_tcp(robot, local_tcp):
    wp, wq = get_wrist_pose(robot)
    return np.asarray(wp) + np.asarray(p.rotateVector(wq, local_tcp.tolist()))


def generator_joint_move(robot, target, seconds=MOVE_TIME):
    start = get_joints(robot)
    target = np.asarray(target, dtype=float)
    seconds = required_duration(start, target, seconds)
    frames = max(1, round(seconds / DT))
    for i in range(frames):
        command_joints(robot, start + quintic((i + 1) / frames) * (target - start))
        yield
    for _ in range(SETTLE_MAX_STEPS):
        command_joints(robot, target)
        if np.linalg.norm(get_joints(robot) - target) < SETTLE_TOLERANCE:
            break
        yield
    if np.linalg.norm(get_joints(robot) - target) > 0.20:
        raise RuntimeError(f"Robot {robot_name(robot)} background home motion failed")


def pickup_generator(belt):
    """Advance once per step(). Select the FIRST eligible passing object.

    This generator never steps physics itself. It can therefore be run while
    the receiving robot plans and moves the previous object's placement.
    """
    robot = robot_a if belt == "A" else robot_b
    tool = GRIPPER_TCP if belt == "A" else SUCTION_TCP
    standby = inner_pickup(belt) + [0, 0, PICKUP_HOVER_HEIGHT]
    home = home_a if belt == "A" else home_b
    direction = 1 if belt == "A" else -1  # expected travel in Y at inner edge

    # After handoff, the source arm immediately heads back toward its belt.
    print(f"[ASYNC] Robot {robot_name(robot)} returning for next object", flush=True)
    yield from generator_joint_move(robot, home, MOVE_TIME)
    print(f"[ASYNC] Robot {robot_name(robot)} moving into HIGH pickup standby", flush=True)
    steady_frames = 0
    for _ in range(round(PREPOSITION_TIME / DT)):
        command_realtime_tcp(robot, standby, DOWN, tool)
        hover_now = float(np.linalg.norm(actual_tcp(robot, tool) - standby))
        steady_frames = steady_frames + 1 if hover_now < 0.012 else 0
        yield
        # A successful arm should begin scanning immediately, not waste a
        # fixed 2.5-second dwell after it has already reached the hover.
        if steady_frames >= 18:
            break
    hover_error = float(np.linalg.norm(actual_tcp(robot, tool) - standby))
    print(f"[ASYNC] Robot {robot_name(robot)} standby error: {hover_error:.4f} m", flush=True)
    if hover_error > 0.055:
        raise RuntimeError(f"Robot {robot_name(robot)} cannot reach its pickup standby")

    prior = {}
    selected = None
    interaction = None
    passes = 0
    max_frames = round(PICKUP_MAX_WAIT_LAPS * 2 * math.pi / BELT_ANGULAR_SPEED / DT)
    for _ in range(max_frames):
        loads = loads_on_belt(belt)
        if not loads:
            return None
        positions = {load["body"]: np.asarray(get_cube_pose(load["body"])[0])
                     for load in loads}
        if selected is None:
            choices = []
            for load in loads:
                body = load["body"]
                pos = positions[body]
                # Both robot pickups are on the inner edge; B approaches from
                # positive Y, A from negative Y.
                remaining = -direction * pos[1]
                prev = prior.get(body)
                approaching = (prev is not None and
                               direction * (pos[1] - prev[1]) > 1e-6)
                if (approaching and 0.02 <= remaining <= PICKUP_APPROACH_Y and
                        abs(pos[0] - inner_pickup(belt)[0]) <= TRACK_WINDOW_X):
                    choices.append((remaining, body, load["type"]))
            if choices:
                # Whichever eligible item reaches the inner edge first wins.
                _, body, kind = min(choices)
                selected = (body, kind)
                interaction = ObjectInteraction(robot_a, robot_b, body)
                print(f"[ASYNC] Conveyor {belt}: first available -> "
                      f"{kind} #{body} (not a predetermined sequence)", flush=True)
        target = standby.copy()
        if selected is not None:
            body, kind = selected
            pos = positions.get(body)
            old = prior.get(body)
            if pos is None:
                selected = None
                interaction = None
            else:
                remaining = -direction * pos[1]
                approaching = (old is not None and
                               direction * (pos[1] - old[1]) >= -1e-5)
                if approaching and 0 <= remaining <= PICKUP_APPROACH_Y:
                    if not FIXED_PICKUP_MODE:
                        delta = np.clip(TRACK_FOLLOW_GAIN *
                                        (pos[:2] - inner_pickup(belt)[:2]),
                                        -TRACK_MAX_SHIFT, TRACK_MAX_SHIFT)
                        target[:2] += delta
                    progress = np.clip((PICKUP_APPROACH_Y - remaining) /
                                       (PICKUP_APPROACH_Y - PICKUP_DESCENT_FINISH_Y),
                                       0.0, 1.0)
                    target[2] = CUBE_Z + PICKUP_HOVER_HEIGHT * (1 - quintic(progress))

                # Crossing is detected from measured positions, not predicted
                # future cube positions. Source/load ownership changes before
                # the next p.stepSimulation() call.
                crossed = (old is not None and
                           direction * old[1] < 0 <= direction * pos[1] and
                           abs(pos[0] - inner_pickup(belt)[0]) < 0.02)
                if crossed:
                    passes += 1
                    error = float(np.linalg.norm(actual_tcp(robot, tool) - pos))
                    print(f"[ASYNC] Robot {robot_name(robot)} pickup pass {passes}: "
                          f"{kind} #{body}, TCP error {error:.4f} m", flush=True)
                    if error <= TRACK_CAPTURE_MAX_ERROR and error <= CONTACT_TOLERANCE:
                        if robot == robot_a:
                            success = interaction.robot_a_grasp()
                        else:
                            # The stock robot_b_grasp() is ONLY for A->B
                            # handoffs. attach_object() is its general grasp.
                            success = interaction.attach_object(robot_b)
                        if success:
                            unbind_load(belt, body)
                            p.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0])
                            print(f"[ASYNC] Robot {robot_name(robot)} owns "
                                  f"{kind} #{body}; lifting", flush=True)
                            lift_start = actual_tcp(robot, tool).copy()
                            cube_z_before = get_cube_pose(body)[0][2]
                            n = round(PRECISION_LIFT_TIME / DT)
                            for frame in range(n):
                                lift = lift_start + [0, 0, 0.22 * (frame + 1) / n]
                                command_realtime_tcp(robot, lift, DOWN, tool)
                                yield
                            for _ in range(60):
                                command_realtime_tcp(robot,
                                                     lift_start + [0, 0, 0.22],
                                                     DOWN, tool)
                                yield
                            lifted = get_cube_pose(body)[0][2] - cube_z_before
                            if lifted < 0.12 or interaction.object_owner != robot:
                                raise RuntimeError(f"Robot {robot_name(robot)} lift failed: {lifted:.3f} m")
                            print(f"[ASYNC] Robot {robot_name(robot)} "
                                  f"PICKUP COMPLETE: {kind} #{body}, lift {lifted:.3f} m",
                                  flush=True)
                            return body, kind, interaction
                    # Missed this item. Search next available approaching body.
                    selected = None
                    interaction = None
        command_realtime_tcp(robot, target, DOWN, tool)
        prior = positions
        yield

    raise RuntimeError(f"Robot {robot_name(robot)} could not intercept an object "
                       f"on Conveyor {belt} within {PICKUP_MAX_WAIT_LAPS} laps")


def spawn_pickup(belt):
    global ACTIVE_PICKUP, READY_PICKUP, PICKUP_FAILURE
    if ACTIVE_PICKUP is not None or READY_PICKUP is not None:
        raise RuntimeError("Background pickup already pending")
    PICKUP_FAILURE = None
    ACTIVE_PICKUP = pickup_generator(belt)


def receive_pickup(belt):
    global READY_PICKUP
    # During this wait, the source robot is working; this will only block if
    # the previous receiver finished placing before the next pickup completed.
    start = elapsed
    while READY_PICKUP is None:
        if PICKUP_FAILURE is not None:
            raise PICKUP_FAILURE
        if ACTIVE_PICKUP is None:
            raise RuntimeError("Pickup task ended without an object")
        step()
        if elapsed - start > PICKUP_MAX_WAIT_LAPS * 2 * math.pi / BELT_ANGULAR_SPEED + 10:
            raise RuntimeError("Timed out waiting for background pickup")
    done = READY_PICKUP
    READY_PICKUP = None
    return done




def perform_handoff_a_to_b(body, object_type, interaction):
    """The proven original forward handoff, extracted from transfer_object()."""
    if interaction.object_owner != robot_a:
        raise RuntimeError("Forward handoff requested without Robot A holding the load")
    relative_a = relative_cube_pose(robot_a, body)
    handoff_pos, handoff_ori = timed("A->B handoff IK", find_handoff,
                                     relative_a, object_type)
    a_wp, a_wq = wrist_for_cube_pose(handoff_pos, handoff_ori, *relative_a)
    contact = handoff_pos + [CUBE_SIZE / 2, 0, 0]
    precontact = contact + PREHANDOFF_OFFSET
    b_wp = wrist_for_tcp(precontact, SUCTION_SIDE, SUCTION_TCP)
    qa = calculate_ik(robot_a, a_wp, a_wq)
    qb = calculate_ik(robot_b, b_wp, SUCTION_SIDE)
    timed("A->B coordinated motion", move_both, qa, qb)
    actual_pos = np.asarray(get_cube_pose(body)[0])
    move_tcp(robot_b, actual_pos + [CUBE_SIZE / 2, 0, 0],
             SUCTION_SIDE, SUCTION_TCP)
    if not interaction.robot_b_grasp() or interaction.object_owner != robot_b:
        raise RuntimeError("A->B handoff failed")
    return relative_cube_pose(robot_b, body)
















def command_follow_object(robot, body, relative, ideal_position, ideal_orientation):
    """IK streaming makes the carried object follow the moving belt arc."""
    wrist, orientation = wrist_for_cube_pose(
        ideal_position, ideal_orientation, *relative)
    lower, upper = get_limits(robot)
    current = get_joints(robot)
    q = np.asarray(p.calculateInverseKinematics(
        robot, END_LINK, wrist.tolist(), targetOrientation=orientation,
        lowerLimits=lower.tolist(), upperLimits=upper.tolist(),
        jointRanges=(upper - lower).tolist(), restPoses=current.tolist(),
        maxNumIterations=45, residualThreshold=1e-3
    )[:JOINT_COUNT], dtype=float)
    if not np.all(np.isfinite(q)):
        raise RuntimeError("Placement matching IK returned nonfinite joints")
    q = np.clip(q, lower, upper)
    target = current + np.clip(q - current,
                               -MAX_PICKUP_JOINT_CHANGE_PER_STEP,
                               MAX_PICKUP_JOINT_CHANGE_PER_STEP)
    command_joints(robot, target)


def plan_high_placement_hold(receiver, placement, relative, object_type):
    """Plan a fully elevated hold, without ever going to belt height first."""
    if receiver != robot_b:
        raise RuntimeError("Final submission has no reverse transfer")
    start = get_joints(robot_b)
    final = np.asarray(placement["path"][-1])
    position = np.asarray(placement["position"], dtype=float)
    orientation = placement["orientation"]
    original_prefix = [np.asarray(q) for q in placement["path"][:-1]]
    for height in (PLACEMENT_HIGH_HOVER, 0.21, 0.18, PLACEMENT_MIN_HOVER):
        if height <= placement.get("height", 0.12) + 0.001:
            continue
        high_wrist, high_ori = wrist_for_cube_pose(
            position + [0, 0, height], orientation, *relative)
        try:
            high_q = calculate_ik(robot_b, high_wrist, high_ori,
                                  reference=original_prefix[-1], quick=True)
        except RuntimeError:
            continue
        good, _, _ = configuration_valid(
            robot_b, high_q, relative_b=relative, object_type=object_type)
        if not good:
            continue
        good, _, _ = validate_joint_path(
            robot_b, high_q, final, relative_b=relative,
            allow_final_contact=True, object_type=object_type)
        if not good:
            continue
        good, _, _ = validate_joint_path(
            robot_b, start, high_q, relative_b=relative, object_type=object_type)
        if good:
            return [high_q], height
        if original_prefix:
            chain = original_prefix + [high_q]
            starts_ok, _, _ = validate_joint_path(
                robot_b, start, chain[0], relative_b=relative,
                object_type=object_type)
            legs_ok = all(validate_joint_path(
                robot_b, chain[i-1], chain[i], relative_b=relative,
                object_type=object_type)[0] for i in range(1, len(chain)))
            if starts_ok and legs_ok:
                return chain, height
    raise RuntimeError("Robot B has no validated HIGH placement hold pose")



def move_placement_segment(receiver, target, duration=MOVE_TIME):
    """Use unchanged, previously successful joint motor/settle controller."""
    if receiver != robot_b:
        raise RuntimeError("Final submission supports Robot B placement only")
    move_joints(robot_b, target, duration)



def moving_slot_entry(belt, fixed_release_position):
    """Where an available conveyor slot is when final descent begins.

    The slot advances to the validated inner-edge release point during a
    nominal 0.50 s descent. The start point must itself be inside the narrow
    Robot A/B reachable inner-edge work envelope.
    """
    center = belt_center(belt)
    p0 = np.asarray(fixed_release_position)
    release_phase = math.atan2((p0[1] - center[1]) / BELT_RADIUS_Y,
                               (p0[0] - center[0]) / BELT_RADIUS_X)
    phase_entry = release_phase - BELT_ANGULAR_SPEED * PLACEMENT_DESCENT_SECONDS
    entry = ellipse_path(center, phase_entry)
    local = inner_pickup(belt)
    inside = (abs(entry[0] - local[0]) <= PLACEMENT_GATE_WINDOW_X and
              abs(entry[1] - local[1]) <= PLACEMENT_GATE_WINDOW_Y)
    return entry, phase_entry, inside










def _timed_placement_gap(placement_point, descend_seconds):
    """Return time to wait HIGH so a wide gap passes the fixed release point.

    Objects on this simulation's destination belt travel with a common
    angular speed. Planning from each load's *actual* phase_offset is more
    reliable than chasing one of a dozen imaginary slot numbers.
    """
    if not DESTINATION_LOADS:
        return PLACEMENT_MIN_HOLD_SECONDS, float("inf")

    point = np.asarray(placement_point, dtype=float)
    lap = 2.0 * math.pi / BELT_ANGULAR_SPEED
    # The same fixed point was validated by the successful collision planner.
    # Check a window on either side of predicted motor completion. We use a
    # stricter planning threshold than the true release threshold.
    for threshold in (PLACEMENT_SLOT_CLEARANCE, 0.33):
        tests = int(math.ceil(lap / PLACEMENT_GAP_SAMPLE)) + 2
        for k in range(tests):
            wait = PLACEMENT_MIN_HOLD_SECONDS + k * PLACEMENT_GAP_SAMPLE
            arrival = wait + descend_seconds
            clearances = [belt_spacing("B", point, seconds_ahead=arrival + delta)
                          for delta in (-PLACEMENT_ARRIVAL_MARGIN,
                                        0.0, PLACEMENT_ARRIVAL_MARGIN)]
            nearest = min(clearances)
            if nearest >= threshold:
                return wait, nearest
    raise RuntimeError("No collision-free Conveyor B placement gap predicted")


def wait_high_for_belt_gap(robot, body, placement, final_joints, hover_height):
    """Wait at an IK-validated elevated pose, BEFORE lowering the object.

    This makes every descent target a *static, reachable* place pose. The belt
    advances underneath it to provide an open gap, rather than asking the
    robot to chase a slot around an ellipse after reaching belt height.
    """
    if robot != robot_b:
        raise RuntimeError("Only Robot B can place in the final demonstration")
    high = get_joints(robot_b).copy()
    object_z = float(get_cube_pose(body)[0][2])
    clearance = object_z - CUBE_Z
    if clearance < PLACEMENT_MIN_HOVER - 0.03:
        raise RuntimeError(f"Placement hold too low ({clearance:.3f} m)")
    duration = required_duration(high, np.asarray(final_joints),
                                 PLACEMENT_DESCENT_SECONDS)
    # Motor settling varies slightly. The gap search allows tolerance on both
    # sides of this estimate and the final release uses current measured pose.
    release_estimate = duration + PLACEMENT_SETTLE_ESTIMATE + \
                       PLACEMENT_STABILIZE_SECONDS + PLACEMENT_SHORT_FOLLOW_SECONDS
    hold, predicted_gap = _timed_placement_gap(
        placement["position"], release_estimate)
    print(f"[BELT B] HOLD HIGH {clearance:.3f} m; safe gap arriving in "
          f"{hold:.2f}s; predicted nearest clearance "
          f"{predicted_gap:.3f} m", flush=True)
    end = elapsed + hold
    while elapsed < end - 0.5 * DT:
        command_joints(robot_b, high)
        step()  # Robot A's pickup progresses during this wait.
    return hold


def _release_geometry(body, kind):
    """Measured, never guessed, collision and belt-alignment geometry."""
    pos, ori = get_cube_pose(body)
    pos = np.asarray(pos, dtype=float)
    phase = math.atan2((pos[1] - BELT_B_CENTER[1]) / BELT_RADIUS_Y,
                       (pos[0] - BELT_B_CENTER[0]) / BELT_RADIUS_X)
    track = ellipse_path(BELT_B_CENTER, phase)
    error = float(np.linalg.norm(pos - track))
    gap = belt_spacing("B", track)
    upright = object_is_upright(kind, ori, tolerance=0.27)
    return pos, ori, phase, track, error, gap, upright


def release_at_reachable_point(body, kind, interaction, relative, placement):
    """Perform a SHORT follow-through and release at the reachable inner edge.

    Unlike the old implementation there is no 0.55-second pursuit of a
    possibly unreachable virtual slot. Static IK was collision-validated by
    find_place(); the moving follow-through is limited to about 6-7 cm.
    The grasp stays active unless geometry and clearance pass BEFORE release.
    """
    target_position = np.asarray(placement["position"], dtype=float)
    orientation = placement["orientation"]
    if interaction.object_owner != robot_b:
        raise RuntimeError("Robot B lost object before placement")

    # Let motor tracking converge to the REACHABLE placement pose first.
    for _ in range(max(1, round(PLACEMENT_STABILIZE_SECONDS / DT))):
        command_follow_object(robot_b, body, relative, target_position, orientation)
        step()

    # Small, optional belt-speed motion near the validated reachable point.
    # Never chase an arbitrary slot across a large stretch of the conveyor.
    phase_zero = math.atan2((target_position[1] - BELT_B_CENTER[1]) / BELT_RADIUS_Y,
                            (target_position[0] - BELT_B_CENTER[0]) / BELT_RADIUS_X)
    start = elapsed
    follow_frames = max(1, round(PLACEMENT_SHORT_FOLLOW_SECONDS / DT))
    for i in range(follow_frames):
        delta = min(PLACEMENT_SHORT_FOLLOW_SECONDS, elapsed - start + DT)
        ideal = ellipse_path(BELT_B_CENTER, phase_zero + BELT_ANGULAR_SPEED * delta)
        command_follow_object(robot_b, body, relative, ideal, orientation)
        step()

    # If the short follow caused unexpected motor lag, try correcting back to
    # the previously validated fixed release point instead of chasing onward.
    for correction in range(max(1, round(PLACEMENT_MAX_CORRECTION_SECONDS / DT)) + 1):
        pos, ori, phase, track, error, gap, upright = _release_geometry(body, kind)
        rotation_ok = orientation_error(ori, orientation) <= 0.48
        acceptable = (error <= MAX_DESTINATION_SNAP and
                      gap >= PLACEMENT_RELEASE_SPACING and
                      upright and rotation_ok)
        if acceptable:
            captured_pose = (tuple(pos), tuple(ori))
            # All checks are BEFORE detaching. The captured pose is used for
            # the kinematic belt registration to avoid post-release drift.
            if not interaction.release_object(robot_b):
                raise RuntimeError("Robot B could not detach the placed object")
            if interaction.object_owner is not None:
                raise RuntimeError("Object ownership did not clear after release")
            register_load("B", body, kind, planned_upright=orientation,
                          release_pose=captured_pose)
            print(f"[BELT B] RELEASED {kind} #{body} at reachable inner edge; "
                  f"belt alignment {error*1000:.1f} mm, "
                  f"spacing {gap:.3f} m", flush=True)
            # Empty tool retracts upward while following the belt. This does
            # not perturb the object's already-registered conveyor motion.
            release_phase = phase
            retract_frames = max(1, round(FOLLOW_RETRACT_SECONDS / DT))
            for tick in range(retract_frames):
                t = (tick + 1) * DT
                next_phase = release_phase + BELT_ANGULAR_SPEED * t
                retreat_object_pose = ellipse_path(BELT_B_CENTER, next_phase)
                retreat_object_pose[2] += 0.14 * quintic(t / FOLLOW_RETRACT_SECONDS)
                # Keep the same measured object-to-wrist transform as before
                # release; this produces a smooth rising tool motion without
                # erroneously assuming the placement tool is SUCTION_SIDE.
                command_follow_object(robot_b, body, relative,
                                      retreat_object_pose, orientation)
                step()
            return True
        if correction < round(PLACEMENT_MAX_CORRECTION_SECONDS / DT):
            command_follow_object(robot_b, body, relative,
                                  target_position, orientation)
            step()

    print(f"[BELT B] Placement NOT released: error={error:.3f} m, "
          f"gap={gap:.3f} m, upright={upright}. "
          "Returning high to resynchronize safely.", flush=True)
    return False


def place_received_object(source_belt, body, object_type, interaction, relative):
    """One-way placement with timed high hover, no low-height chase loop."""
    if source_belt != "A" or interaction.object_owner != robot_b:
        raise RuntimeError("Destination receiver must be Robot B")
    simulate(54)
    retreat_robot_b(body, relative)
    placement = timed("B placement IK", find_place,
                      relative, body, object_type)
    approach, hover_height = plan_high_placement_hold(
        robot_b, placement, relative, object_type)
    for waypoint in approach:
        move_placement_segment(robot_b, waypoint)
    high_joints = get_joints(robot_b).copy()
    final_joints = placement["path"][-1]

    for attempt in range(PLACEMENT_MAX_RETRIES):
        if attempt:
            print(f"[BELT B] Re-timing safe placement gap (recovery "
                  f"{attempt}/{PLACEMENT_MAX_RETRIES - 1})", flush=True)
        wait_high_for_belt_gap(robot_b, body, placement,
                               final_joints, hover_height)
        # Existing collision-validated path is retained. This is a descent to
        # ONE reachable fixed pose, not a moving-slot chase at belt level.
        move_placement_segment(robot_b, final_joints,
                               duration=PLACEMENT_DESCENT_SECONDS)
        if release_at_reachable_point(body, object_type, interaction,
                                      relative, placement):
            break
        # Never wait for another object at low height. Lift the carried object
        # back to its collision-validated hold; at most one recovery is made.
        move_placement_segment(robot_b, high_joints)
        if interaction.object_owner != robot_b:
            raise RuntimeError("Robot B lost grasp during safe recovery")
    else:
        raise RuntimeError(f"Robot B could not safely place {object_type} "
                           f"#{body}; no object was deliberately released")
    move_placement_segment(robot_b, home_b)
    DIRECTIONAL_COUNTS["A"] += 1
    print(f"[DONE] {object_type} #{body}: Conveyor A -> Conveyor B", flush=True)



# ============================================================
# FOUR-OBJECT DESTINATION SPACING — POST-TRANSFER CORRECTION
# ============================================================

# Belts are kinematically animated. The existing placement controller has
# already verified safe real release points; its timings and paths are left
# untouched. We smooth only the small phase differences on the destination
# belt AFTER all transfers, avoiding any chance of destabilizing the grasp,
# handoff, safety gating, or simultaneous next-object pickup.
# Belt tile speed (1.10 rad/s) remains unchanged. During correction the
# kinematically carried loads drift slightly relative to the visual tiles.
SPACING_MAX_PEAK_PHASE_ADJUST_RATE = 0.17  # extra rad/s, correction only
SPACING_MIN_CORRECTION_SECONDS = 3.0


def calculate_uniform_phase_adjustments(loads):
    """Smallest least-squares movement into equal phase gaps on an ellipse.

    Sorting unwrapped offsets preserves cyclic object order. Interpolating
    each offset linearly preserves a nonzero gap between every neighboring
    pair, so objects cannot overtake or cross during the adjustment.

    Returns [(load, original_phase_offset, angular_correction), ...].
    """
    count = len(loads)
    if count < 2:
        return []
    period = 2.0 * math.pi
    ordered = sorted(
        ((float(load["phase_offset"]) % period, load) for load in loads),
        key=lambda pair: pair[0],
    )
    ideal_increment = period / count
    # Anchor all ideal slots near the measured layout, rather than pinning
    # the first object and making the other three do all the moving.
    anchor = sum(
        phase - index * ideal_increment
        for index, (phase, _) in enumerate(ordered)
    ) / count
    return [
        (load, float(load["phase_offset"]),
         (anchor + index * ideal_increment) - phase)
        for index, (phase, load) in enumerate(ordered)
    ]


def equalize_destination_spacing():
    """Smoothly finish with N equal angular gaps, no teleporting or new IK.

    This is purely a kinematic presentation correction. It is deliberately
    postponed until AFTER the last physical handoff/release, so the previous
    successful placement process and collision checks are unaffected.
    """
    count = len(DESTINATION_LOADS)
    if count < 2:
        return
    adjustments = calculate_uniform_phase_adjustments(DESTINATION_LOADS)
    greatest = max(abs(delta) for _, _, delta in adjustments)
    if greatest < 1e-5:
        print('[SPACING] Conveyor B already evenly spaced', flush=True)
        return

    # quintic interpolation has max normalized slope 1.875. Limit the extra
    # relative angular velocity, keeping belt transport visibly smooth.
    duration = max(
        SPACING_MIN_CORRECTION_SECONDS,
        1.875 * greatest / SPACING_MAX_PEAK_PHASE_ADJUST_RATE,
    )
    frames = max(1, math.ceil(duration / DT))
    print(f'[SPACING] Gently evening {count} destination objects: '
          f'max phase correction {math.degrees(greatest):.1f} degrees '
          f'over {frames * DT:.1f} simulated seconds', flush=True)
    for frame in range(frames):
        fraction = quintic((frame + 1) / frames)
        for load, initial, shift in adjustments:
            load['phase_offset'] = initial + fraction * shift
        step()

    phase_angles = sorted(
        float(load['phase_offset']) % (2.0 * math.pi)
        for load in DESTINATION_LOADS
    )
    gaps = [
        (phase_angles[(i + 1) % count] - phase_angles[i]) % (2.0 * math.pi)
        for i in range(count)
    ]
    wanted = 2.0 * math.pi / count
    largest_error = max(abs(gap - wanted) for gap in gaps)
    if largest_error > 1e-6:
        raise RuntimeError(
            f'Destination spacing did not converge: {largest_error:.6f} rad'
        )
    print('[SPACING] PASS: all destination objects equally spaced '
          f'({360.0 / count:.1f} degrees apart)', flush=True)


def verify_round(destination, expected):
    """Verify four real loads: on the ellipse, upright, and non-overlapping."""
    if destination != "B":
        raise RuntimeError("Only final Conveyor B verification is supported")
    loads = list(DESTINATION_LOADS)
    if len(loads) != expected or SOURCE_LOADS:
        raise RuntimeError(
            f"Expected {expected} on B and zero on A; "
            f"found B={len(loads)}, A={len(SOURCE_LOADS)}")
    positions = []
    for load in loads:
        body = load["body"]
        pos, ori = get_cube_pose(body)
        radius = math.hypot((pos[0] - BELT_B_CENTER[0]) / BELT_RADIUS_X,
                            (pos[1] - BELT_B_CENTER[1]) / BELT_RADIUS_Y)
        if abs(radius - 1.0) > 0.04 or abs(pos[2] - CUBE_Z) > 0.05:
            raise RuntimeError(f"{load['type']} #{body} off Conveyor B")
        if not object_is_upright(load["type"], ori):
            raise RuntimeError(f"{load['type']} #{body} tilted on Conveyor B")
        positions.append(np.asarray(pos)[:2])
    nearest = float("inf")
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            separation = float(np.linalg.norm(positions[i] - positions[j]))
            nearest = min(nearest, separation)
            if separation < OBJECT_SEPARATION:
                raise RuntimeError(f"Objects {i+1} and {j+1} overlap on B: "
                                   f"{separation:.3f} m")
    print(f"[PASS] ALL {expected} objects safely placed on Conveyor B", flush=True)
    if expected > 1:
        print(f"[PASS] Nearest object spacing: {nearest:.3f} m", flush=True)



def pass_entire_belt(source):
    """One direction only; pick the first reachable shape, with overlap."""
    if source != "A":
        raise RuntimeError("Reverse transfers are outside project scope")
    total = len(SOURCE_LOADS)
    if not total or DESTINATION_LOADS:
        raise RuntimeError("Conveyor A must start loaded and B empty")
    print("\n" + "=" * 64, flush=True)
    print(f"FINAL A -> B TRANSFER; {total} objects; PICK NEXT AVAILABLE", flush=True)
    print("=" * 64, flush=True)
    spawn_pickup("A")
    for index in range(total):
        body, kind, interaction = receive_pickup("A")
        print(f"\n[HANDOFF] Object {index + 1}/{total}: {kind} #{body}", flush=True)
        relative = perform_handoff_a_to_b(body, kind, interaction)
        if SOURCE_LOADS:
            spawn_pickup("A")
            print("[PIPELINE] Robot A starts next pickup IMMEDIATELY after handoff", flush=True)
        place_received_object("A", body, kind, interaction, relative)
        print(f"[PROGRESS] {index + 1}/{total} complete", flush=True)
    if ACTIVE_PICKUP is not None or READY_PICKUP is not None:
        raise RuntimeError("Pickup task still active after final handoff")
    # Verify the real placements FIRST, then make a short, smooth final
    # adjustment to ideal equal spacing on the kinematic destination belt.
    verify_round("B", total)
    equalize_destination_spacing()
    verify_round("B", total)

# ============================================================
# FINAL PROJECT: 4 SHAPES, CONVEYOR A -> B ONLY
# ============================================================

if not DIRECT_MODE:
    # Backward-compatible startup flags; live keys work in every GUI view.
    starting_view = ("2" if "--side-camera" in sys.argv else
                     "5" if "--overhead" in sys.argv else
                     "3" if "--handoff-camera" in sys.argv else
                     "4" if "--placement-camera" in sys.argv else "1")
    switch_camera(starting_view)
    print("[CAMERA] Focus PyBullet window. 1=Full  2=Pickup  "
          "3=Handoff  4=Placement  5=Overhead  C=Next", flush=True)

failed = False
try:
    shapes = OBJECT_SEQUENCE[:MAX_OBJECTS]
    for index, kind in enumerate(shapes):
        phase = 2 * math.pi * index / len(shapes)
        body = create_object(kind, source_path(elapsed, phase))
        SOURCE_LOADS[body] = {
            "phase_offset": phase, "type": kind,
            "orientation": [0, 0, 0, 1],
        }
    print("\n" + "=" * 64, flush=True)
    print("FINAL DUAL-ARM CONVEYOR TRANSFER: A -> B", flush=True)
    print(f"Four-object order is flexible: {shapes}", flush=True)
    print(f"Joint speed {MAX_VELOCITY:.1f} rad/s, belt speed "
          f"{BELT_ANGULAR_SPEED:.2f} rad/s, motor move {MOVE_TIME:.2f} s", flush=True)
    print("Robot A pickup overlaps Robot B placement; no return transfer", flush=True)
    print("Destination objects remain on Conveyor B after completion", flush=True)
    print("=" * 64, flush=True)
    pass_entire_belt("A")
    print("\n[PROJECT COMPLETE] All shapes transferred from A to B", flush=True)
    print(f"Total simulated time: {elapsed:.1f} s", flush=True)
    for name, duration in TIMINGS.items():
        print(f"{name}: {duration:.3f} s CPU time", flush=True)
except KeyboardInterrupt:
    print("\nSimulation stopped by user", flush=True)
except (RuntimeError, p.error, ValueError) as exc:
    failed = True
    print("\n[FAILED]", exc, flush=True)
    import traceback
    traceback.print_exc()
finally:
    if not DIRECT_MODE and p.isConnected(physics_client):
        print("Conveyor B remains animated for review. Ctrl+C quits.", flush=True)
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
    if failed:
        sys.exit(1)
