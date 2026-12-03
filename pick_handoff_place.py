"""Dual-arm PyBullet pickup, handoff and TOP-DOWN VERTICAL placement.

Robot B keeps its suction-tool axis pointing DOWN at each placement, with
its wrist ABOVE the object. A short, checked Cartesian column is used for
vertical descent and retraction. This is important: a vertical OBJECT path
alone does not guarantee the suction tool approaches from above.

Preserves the existing working pickup, side suction handoff, and four slots.
For cubes, an appropriate cube face is selected as the bottom face; for
cylinders, the handoff must present the cylinder end-cap to Robot B so it can
rotate the cylinder upright while keeping the suction end above the object.
"""

import math
import random
import time
from collections import Counter

import numpy as np
import pybullet as p
import pybullet_data

from end_effectors import create_two_finger_gripper, create_suction_gripper
from object_interaction import ObjectInteraction


# ============================================================
# CONFIGURATION
# ============================================================

DT = 1.0 / 240.0
END_LINK = 6
JOINT_COUNT = 7
MOVE_TIME = 0.85
MAX_VELOCITY = 2.0
MOTOR_FORCE = 200
SETTLE_TOLERANCE = 0.015
SETTLE_MAX_STEPS = 120

TABLE_HEIGHT = 0.35
CUBE_SIZE = 0.10
CYLINDER_RADIUS = 0.05
CYLINDER_HEIGHT = 0.10
OBJECT_Z = TABLE_HEIGHT + CUBE_SIZE / 2
OBJECT_SEQUENCE = ["cube", "cylinder", "cube", "cylinder"]
OBJECT_SPACING = 0.15

PICK_TABLE_X = -1.05
PLACE_TABLE_X = 1.05
PICK_TABLE_HALF = [0.175, 0.20, TABLE_HEIGHT / 2]

# IMPORTANT: the previous revision expanded the table towards Robot B
# (from a 0.175 m to 0.225 m X half-width).  That can physically obstruct
# its lower links.  Restore the original X width and extend ONLY the Y
# width, which is needed for the four 15 cm-spaced placement slots.
PLACE_TABLE_HALF = [0.175, 0.40, TABLE_HEIGHT / 2]

# The original working cube planner preferred x=1.12.  Moving the slot
# centers away from the near edge of Table B gives the arm more space.
PLACEMENT_X = 1.12
PLACEMENT_Y_START = -0.225
RELEASE_CLEARANCE = 0.006

PREFERRED_HANDOFF = np.array([-0.20, 0.20, 0.75])
GRIPPER_TCP = np.array([0.0, 0.0, 0.105])
SUCTION_TCP = np.array([0.0, 0.0, 0.065])
DOWN = p.getQuaternionFromEuler([math.pi, 0, 0])
SUCTION_SIDE = p.getQuaternionFromEuler([0, -math.pi / 2, 0])
PREHANDOFF_OFFSET = np.array([0.12, 0, 0])

ARM_CLEARANCE = 0.001
OBJECT_CLEARANCE = 0.004
PLACEMENT_CONTACT_TOLERANCE = 0.010
ROBOT_ROBOT_CLEARANCE = 0.025
FAST_IK_ITERATIONS = 65
FULL_IK_ITERATIONS = 180

# The old 0.5 s solution was fast but every result hit the table.
# A capped, collision-aware search is worth the extra computation.
PLACEMENT_PLANNING_BUDGET = 8.0
PLACEMENT_POSITION_TOLERANCE = 0.014
PLACEMENT_ORIENTATION_TOLERANCE = 0.11

# Enforce a near-vertical *object-space* line during the last portion of
# placement. Joint-space interpolation between two poses is not vertical.
VERTICAL_WAYPOINT_SPACING = 0.045  # max distance between object Z waypoints
VERTICAL_XY_TOLERANCE = 0.018    # m, checked through each interpolated segment
VERTICAL_ORIENTATION_TOLERANCE = 0.15  # rad
VERTICAL_SEGMENT_SAMPLES = 11
VERTICAL_MOVE_TIME = 0.38
VERTICAL_BEAM_WIDTH = 2

# REQUIRED: wrist-local +Z points toward the object for this suction model.
# At the destination, +Z must point DOWN (not horizontally), and the wrist
# must sit above the object's center. The commanded orientations are stricter
# than the runtime check to allow small IK/tracking errors.
OVERHEAD_TARGET_MAX_TILT = math.radians(9.0)
OVERHEAD_ACTUAL_MAX_TILT = math.radians(16.0)
OVERHEAD_MIN_WRIST_HEIGHT = 0.075
OVERHEAD_MAX_WRIST_XY_OFFSET = 0.055

# Approximate the suction tool in the DIRECT planner for neighbor avoidance.
# This is a collision proxy; the real end_effector remains unchanged.
SUCTION_PROXY_RADIUS = 0.023
SUCTION_PROXY_LENGTH = 0.085
SUCTION_PROXY_OFFSET = 0.048
PLACED_ARM_CLEARANCE = 0.006
PLACED_TOOL_CLEARANCE = 0.008

random.seed(42)
IK_SEED_CACHE = {"A": [], "B": []}
PLACED_OBJECTS = []
PLACEMENT_REJECTIONS = Counter()
PLACEMENT_COLLISION_EXAMPLES = {}
TIMINGS = {"handoff_planning": [], "placement_planning": [], "transfer_total": []}


# ============================================================
# PHYSICS SCENE
# ============================================================

physics_client = p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(DT)
p.setRealTimeSimulation(0)
p.loadURDF("plane.urdf")


def create_table(x, half_extents, rgba):
    collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    visual = p.createVisualShape(
        p.GEOM_BOX, halfExtents=half_extents, rgbaColor=rgba
    )
    return p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=[x, 0, TABLE_HEIGHT / 2],
    )


table_a = create_table(PICK_TABLE_X, PICK_TABLE_HALF, [0.15, 0.45, 0.95, 1])
table_b = create_table(PLACE_TABLE_X, PLACE_TABLE_HALF, [0.15, 0.80, 0.40, 1])

robot_a = p.loadURDF(
    "kuka_iiwa/model.urdf", basePosition=[-0.7, 0, 0], useFixedBase=True
)
robot_b = p.loadURDF(
    "kuka_iiwa/model.urdf",
    basePosition=[0.7, 0, 0],
    baseOrientation=p.getQuaternionFromEuler([0, 0, math.pi]),
    useFixedBase=True,
)

gripper_a = create_two_finger_gripper(robot_a)
suction_b = create_suction_gripper(robot_b)

for arm, tool in [(robot_a, gripper_a), (robot_b, suction_b)]:
    for i in range(-1, p.getNumJoints(arm)):
        for j in range(-1, p.getNumJoints(tool)):
            p.setCollisionFilterPair(arm, tool, i, j, 0)

# Separate DIRECT client for planning only.
ik_client = p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=ik_client)
ik_robot_a = p.loadURDF(
    "kuka_iiwa/model.urdf",
    basePosition=[-0.7, 0, 0],
    useFixedBase=True,
    physicsClientId=ik_client,
)
ik_robot_b = p.loadURDF(
    "kuka_iiwa/model.urdf",
    basePosition=[0.7, 0, 0],
    baseOrientation=p.getQuaternionFromEuler([0, 0, math.pi]),
    useFixedBase=True,
    physicsClientId=ik_client,
)
ik_plane = p.loadURDF("plane.urdf", physicsClientId=ik_client)
IK_COPY = {robot_a: ik_robot_a, robot_b: ik_robot_b}
IK_TABLES = {}
for name, x, half in [
    ("Table A", PICK_TABLE_X, PICK_TABLE_HALF),
    ("Table B", PLACE_TABLE_X, PLACE_TABLE_HALF),
]:
    shape = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=half, physicsClientId=ik_client
    )
    IK_TABLES[name] = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=shape,
        basePosition=[x, 0, TABLE_HEIGHT / 2],
        physicsClientId=ik_client,
    )

# Mirror already-placed objects into the planning world. The original
# planner checked only the carried object's XY footprint, not Robot B's links
# or suction tool against previously placed obstacles.
IK_PLACED_OBJECTS = {}
proxy_shape = p.createCollisionShape(
    p.GEOM_CAPSULE,
    radius=SUCTION_PROXY_RADIUS,
    height=SUCTION_PROXY_LENGTH,
    physicsClientId=ik_client,
)
ik_suction_proxy = p.createMultiBody(
    baseMass=0,
    baseCollisionShapeIndex=proxy_shape,
    basePosition=[0, 0, -10],
    physicsClientId=ik_client,
)


def update_planning_obstacles():
    """Update collision-only copies of placed objects in the DIRECT client."""
    for item in PLACED_OBJECTS:
        gui_body = item["body"]
        if gui_body not in IK_PLACED_OBJECTS:
            if item["type"] == "cube":
                shape = p.createCollisionShape(
                    p.GEOM_BOX,
                    halfExtents=[CUBE_SIZE / 2] * 3,
                    physicsClientId=ik_client,
                )
            else:
                shape = p.createCollisionShape(
                    p.GEOM_CYLINDER,
                    radius=CYLINDER_RADIUS,
                    height=CYLINDER_HEIGHT,
                    physicsClientId=ik_client,
                )
            mirror = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=shape,
                basePosition=[0, 0, -10],
                physicsClientId=ik_client,
            )
            IK_PLACED_OBJECTS[gui_body] = mirror
        pos, ori = get_object_pose(gui_body)
        p.resetBasePositionAndOrientation(
            IK_PLACED_OBJECTS[gui_body], pos, ori, physicsClientId=ik_client
        )


def update_suction_proxy(ghost):
    """Conservative short capsule running from Robot B wrist toward its TCP."""
    state = p.getLinkState(
        ghost, END_LINK, computeForwardKinematics=True, physicsClientId=ik_client
    )
    pos, ori = p.multiplyTransforms(
        state[4], state[5], [0, 0, SUCTION_PROXY_OFFSET], [0, 0, 0, 1]
    )
    p.resetBasePositionAndOrientation(
        ik_suction_proxy, pos, ori, physicsClientId=ik_client
    )


JOINT_LIMITS = {}
for robot in [robot_a, robot_b]:
    lower, upper = [], []
    for j in range(JOINT_COUNT):
        info = p.getJointInfo(robot, j)
        lower.append(info[8])
        upper.append(info[9])
    JOINT_LIMITS[robot] = (np.asarray(lower), np.asarray(upper))


# ============================================================
# GENERAL / TRANSFORMS
# ============================================================

def step():
    p.stepSimulation()


def simulate(steps=30):
    for _ in range(steps):
        step()


def quintic(t):
    t = np.clip(t, 0, 1)
    return 6 * t**5 - 15 * t**4 + 10 * t**3


def robot_name(robot):
    return "A" if robot == robot_a else "B"


def get_joints(robot):
    return np.array([p.getJointState(robot, j)[0] for j in range(JOINT_COUNT)])


def get_wrist_pose(robot):
    state = p.getLinkState(robot, END_LINK, computeForwardKinematics=True)
    return state[4], state[5]


def get_object_pose(body):
    return p.getBasePositionAndOrientation(body)


def orientation_error(q1, q2):
    return 2 * math.acos(np.clip(abs(float(np.dot(q1, q2))), -1, 1))


def timed(label, fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    duration = time.perf_counter() - start
    print(f"{label}: {duration:.3f} s")
    return result, duration


def wrist_for_tcp(tcp_world, orientation, tcp):
    return np.asarray(tcp_world) - np.asarray(
        p.rotateVector(orientation, list(tcp))
    )


def relative_object_pose(robot, body):
    wp, wq = get_wrist_pose(robot)
    op, oq = get_object_pose(body)
    inv_p, inv_q = p.invertTransform(wp, wq)
    return p.multiplyTransforms(inv_p, inv_q, op, oq)


def wrist_for_object_pose(position, orientation, relative_pos, relative_quat):
    inv_p, inv_q = p.invertTransform(relative_pos, relative_quat)
    wp, wq = p.multiplyTransforms(list(position), list(orientation), inv_p, inv_q)
    return np.asarray(wp), wq


def set_ghost_joints(ghost, angles):
    for j in range(JOINT_COUNT):
        p.resetJointState(
            ghost, j, float(angles[j]), physicsClientId=ik_client
        )


def ghost_object_pose(ghost, relative_b):
    state = p.getLinkState(
        ghost, END_LINK, computeForwardKinematics=True, physicsClientId=ik_client
    )
    pos, ori = p.multiplyTransforms(
        state[4], state[5], relative_b[0], relative_b[1]
    )
    return np.asarray(pos), ori


def validate_fk(ghost, angles, position, orientation):
    set_ghost_joints(ghost, angles)
    state = p.getLinkState(
        ghost, END_LINK, computeForwardKinematics=True, physicsClientId=ik_client
    )
    return (
        float(np.linalg.norm(np.asarray(state[4]) - np.asarray(position))),
        orientation_error(state[5], orientation),
    )


def remember_ik(robot, angles):
    cache = IK_SEED_CACHE[robot_name(robot)]
    angles = np.asarray(angles).copy()
    cache[:] = [q for q in cache if np.linalg.norm(q - angles) > 0.12]
    cache.insert(0, angles)
    del cache[10:]


def calculate_ik(robot, position, orientation, reference=None, quick=False):
    """Preserve the fast IK used by the already-working pickup/handoff."""
    position = np.asarray(position, dtype=float)
    current = get_joints(robot)
    reference = current if reference is None else np.asarray(reference, dtype=float)
    ghost = IK_COPY[robot]
    lower, upper = JOINT_LIMITS[robot]
    seeds = [reference]
    if not np.allclose(reference, current, atol=0.05):
        seeds.append(current)
    if not quick:
        seeds.extend(IK_SEED_CACHE[robot_name(robot)][:3])
        seeds.extend([
            np.zeros(7),
            np.array([0, 0.3, 0, -1, 0, 0.5, 0]),
            np.array([0, -0.3, 0, -1, 0, 0.5, 0]),
        ])
    best, best_score = None, float("inf")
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
            jointRanges=(upper - lower).tolist(),
            restPoses=seed.tolist(),
            maxNumIterations=FAST_IK_ITERATIONS if quick else FULL_IK_ITERATIONS,
            residualThreshold=1e-4,
            physicsClientId=ik_client,
        )
        angles = np.asarray(result[:JOINT_COUNT], dtype=float)
        if not np.all(np.isfinite(angles)):
            continue
        if np.any(angles < lower - 1e-4) or np.any(angles > upper + 1e-4):
            continue
        pe, oe = validate_fk(ghost, angles, position, orientation)
        if pe > 0.03 or oe > 0.20:
            continue
        if quick:
            remember_ik(robot, angles)
            return angles
        score = np.linalg.norm(angles - reference) + 2 * pe + oe
        if score < best_score:
            best, best_score = angles.copy(), score
    if best is None:
        raise RuntimeError(
            f"No valid IK for Robot {robot_name(robot)} at {np.round(position, 4)}"
        )
    remember_ik(robot, best)
    return best


# ============================================================
# STABLE OBJECT GEOMETRY
# ============================================================

def object_vertical_half_extent(object_type, orientation):
    mat = np.asarray(p.getMatrixFromQuaternion(orientation)).reshape(3, 3)
    if object_type == "cube":
        return CUBE_SIZE / 2 * float(np.sum(np.abs(mat[2, :])))
    axis = abs(float(mat[2, 2]))
    return CYLINDER_HEIGHT / 2 * axis + CYLINDER_RADIUS * math.sqrt(
        max(0, 1 - axis * axis)
    )


def object_horizontal_radius(object_type):
    if object_type == "cube":
        return CUBE_SIZE * math.sqrt(2) / 2
    # Conservative envelope while a cylinder is rotating.
    return math.hypot(CYLINDER_RADIUS, CYLINDER_HEIGHT / 2)


def stable_orientation(object_type, orientation, tolerance=0.11):
    mat = np.asarray(p.getMatrixFromQuaternion(orientation)).reshape(3, 3)
    if object_type == "cylinder":
        # Either flat circular end is a valid upright cylinder base.
        return abs(float(mat[2, 2])) >= math.cos(tolerance)
    # A cube has six valid face-down orientations, not just four YAWs.
    return np.max(np.abs(mat[2, :])) >= math.cos(tolerance)


def placement_orientations(object_type):
    orientations = []
    if object_type == "cylinder":
        eulers = [
            (roll, 0, yaw)
            for roll in [0, math.pi]
            for yaw in [0, math.pi / 2, math.pi, 3 * math.pi / 2]
        ]
    else:
        eulers = [
            (roll, pitch, yaw)
            for roll in [0, math.pi / 2, -math.pi / 2, math.pi]
            for pitch in [0, math.pi / 2, -math.pi / 2, math.pi]
            for yaw in [0, math.pi / 2, math.pi, 3 * math.pi / 2]
        ]
    for euler in eulers:
        q = p.getQuaternionFromEuler(euler)
        if not stable_orientation(object_type, q, tolerance=0.001):
            continue
        if any(orientation_error(q, existing) < 0.001 for existing in orientations):
            continue
        orientations.append(q)
    return orientations


def suction_down_alignment(wrist_orientation):
    """1.0 means the suction tool's local +Z axis points straight down."""
    axis = np.asarray(
        p.rotateVector(wrist_orientation, [0.0, 0.0, 1.0]), dtype=float
    )
    return float(-axis[2])


def overhead_pose_ok(
    wrist_position, wrist_orientation, object_position, max_tilt
):
    """Check both tool direction AND that the wrist is above the object."""
    if suction_down_alignment(wrist_orientation) < math.cos(max_tilt):
        return False
    wrist_position = np.asarray(wrist_position, dtype=float)
    object_position = np.asarray(object_position, dtype=float)
    if wrist_position[2] - object_position[2] < OVERHEAD_MIN_WRIST_HEIGHT:
        return False
    if np.linalg.norm(wrist_position[:2] - object_position[:2]) > OVERHEAD_MAX_WRIST_XY_OFFSET:
        return False
    return True


def overhead_placement_orientations(relative_b, object_type, target):
    """Stable object poses that make the REAL attached suction wrist top-down.

    The gripper attaches at handoff and the wrist/object transform is fixed.
    We must derive required wrist direction from that measured transform;
    simply giving the object an upright orientation does NOT do this.
    """
    result = []
    for object_orientation in placement_orientations(object_type):
        wp, wq = wrist_for_object_pose(target, object_orientation, *relative_b)
        if not overhead_pose_ok(
            wp, wq, target, max_tilt=OVERHEAD_TARGET_MAX_TILT
        ):
            continue
        # Prefer a vertical tool axis; tie-break by current wrist rotation.
        result.append((
            object_orientation,
            -suction_down_alignment(wq),
        ))
    result.sort(key=lambda item: item[1])
    return [orientation for orientation, _ in result]


def predicted_handoff_allows_overhead(handoff_orientation, object_type):
    """The side-facing B wrist at handoff fixes which face/end cap it grabs.

    A cylinder MUST be gripped on an end cap so it can finish vertical with
    the suction tool pointing down. Cubes may be gripped on any cube face.
    """
    _inv_p, inv_side = p.invertTransform([0, 0, 0], SUCTION_SIDE)
    _zero, predicted_rel_ori = p.multiplyTransforms(
        [0, 0, 0], inv_side, [0, 0, 0], handoff_orientation
    )
    for yaw in (0, math.pi / 2, math.pi, -math.pi / 2):
        wrist_down = p.getQuaternionFromEuler([math.pi, 0, yaw])
        _, object_final_ori = p.multiplyTransforms(
            [0, 0, 0], wrist_down, [0, 0, 0], predicted_rel_ori
        )
        if stable_orientation(object_type, object_final_ori, tolerance=0.06):
            return True
    return False


def placement_slot(index):
    return np.array([
        PLACEMENT_X,
        PLACEMENT_Y_START + index * OBJECT_SPACING,
        OBJECT_Z + RELEASE_CLEARANCE,
    ])


def placement_target(index, object_type):
    return placement_slot(index)


# ============================================================
# COLLISIONS (NEVER IGNORE ARM/TABLE COLLISIONS)
# ============================================================

def object_clearance_valid(
    position, orientation, object_type, allow_place_contact=False
):
    bottom = position[2] - object_vertical_half_extent(object_type, orientation)
    radius = object_horizontal_radius(object_type)
    for name, x, half in [
        ("Table A", PICK_TABLE_X, PICK_TABLE_HALF),
        ("Table B", PLACE_TABLE_X, PLACE_TABLE_HALF),
    ]:
        overlaps = (
            abs(position[0] - x) < half[0] + radius
            and abs(position[1]) < half[1] + radius
        )
        if not overlaps:
            continue
        required = TABLE_HEIGHT + OBJECT_CLEARANCE
        if name == "Table B" and allow_place_contact:
            required = TABLE_HEIGHT - PLACEMENT_CONTACT_TOLERANCE
        if bottom < required:
            return False, f"object/{name} bottom={bottom:.3f}"
    for placed in PLACED_OBJECTS:
        other_pos, other_ori = get_object_pose(placed["body"])
        # Overflying a previous object is safe if the carried object's
        # lowest point clears the previous object's highest point.
        previous_top = other_pos[2] + object_vertical_half_extent(
            placed["type"], other_ori
        )
        if bottom > previous_top + OBJECT_CLEARANCE:
            continue
        min_distance = (
            object_horizontal_radius(object_type)
            + object_horizontal_radius(placed["type"])
            + 0.005
        )
        if np.linalg.norm(np.asarray(position[:2]) - np.asarray(other_pos[:2])) < min_distance:
            return False, "carried object/previously placed object"
    return True, ""


def configuration_valid(
    robot, angles, relative_pose=None, object_type=None, allow_place_contact=False
):
    lower, upper = JOINT_LIMITS[robot]
    if np.any(angles < lower - 1e-4) or np.any(angles > upper + 1e-4):
        return False, "joint limit"
    ghost = IK_COPY[robot]
    set_ghost_joints(ghost, angles)
    if robot == robot_b and PLACED_OBJECTS:
        update_planning_obstacles()
        update_suction_proxy(ghost)
    p.performCollisionDetection(physicsClientId=ik_client)
    for name, table in IK_TABLES.items():
        contacts = p.getClosestPoints(
            ghost, table, distance=ARM_CLEARANCE, physicsClientId=ik_client
        )
        contacts = [c for c in contacts if c[3] != -1]
        if contacts:
            closest = min(contacts, key=lambda c: c[8])
            return (
                False,
                f"arm/{name} link={closest[3]} distance={closest[8]:+.3f}m",
            )
    contacts = p.getClosestPoints(
        ghost, ik_plane, distance=ARM_CLEARANCE, physicsClientId=ik_client
    )
    contacts = [c for c in contacts if c[3] != -1]
    if contacts:
        closest = min(contacts, key=lambda c: c[8])
        return False, f"arm/ground link={closest[3]} distance={closest[8]:+.3f}m"
    if robot == robot_b and PLACED_OBJECTS:
        for item in PLACED_OBJECTS:
            obstacle = IK_PLACED_OBJECTS[item["body"]]
            arm_contacts = p.getClosestPoints(
                ghost, obstacle, distance=PLACED_ARM_CLEARANCE,
                physicsClientId=ik_client,
            )
            arm_contacts = [c for c in arm_contacts if c[3] != -1]
            if arm_contacts:
                return False, "robot B arm/previously placed object"
            tool_contacts = p.getClosestPoints(
                ik_suction_proxy, obstacle, distance=PLACED_TOOL_CLEARANCE,
                physicsClientId=ik_client,
            )
            if tool_contacts:
                return False, "suction tool/previously placed object"
    if relative_pose is not None:
        op, oq = ghost_object_pose(ghost, relative_pose)
        okay, reason = object_clearance_valid(
            op, oq, object_type, allow_place_contact
        )
        if not okay:
            return False, reason
    return True, ""


def validate_joint_path(
    robot,
    start,
    target,
    relative_pose=None,
    object_type=None,
    allow_final_contact=False,
    samples=14,
):
    start, target = np.asarray(start), np.asarray(target)
    for i, t in enumerate(np.linspace(0, 1, samples)):
        q = start + quintic(t) * (target - start)
        # Contact tolerance only in the final portion of the lowering path.
        contact_ok = allow_final_contact and i >= samples - 3
        okay, reason = configuration_valid(
            robot,
            q,
            relative_pose=relative_pose,
            object_type=object_type,
            allow_place_contact=contact_ok,
        )
        if not okay:
            return False, reason
    return True, ""


def validate_dual_path(start_a, target_a, start_b, target_b):
    for t in np.linspace(0, 1, 16):
        s = quintic(t)
        set_ghost_joints(ik_robot_a, start_a + s * (target_a - start_a))
        set_ghost_joints(ik_robot_b, start_b + s * (target_b - start_b))
        contacts = p.getClosestPoints(
            ik_robot_a,
            ik_robot_b,
            distance=ROBOT_ROBOT_CLEARANCE,
            physicsClientId=ik_client,
        )
        if any(c[3] != -1 and c[4] != -1 for c in contacts):
            return False
    return True


# ============================================================
# MOTION (PRESERVE THE WORKING CONTROL SEQUENCE)
# ============================================================

def command_joints(robot, target):
    for j in range(JOINT_COUNT):
        p.setJointMotorControl2(
            robot,
            j,
            p.POSITION_CONTROL,
            targetPosition=float(target[j]),
            force=MOTOR_FORCE,
            maxVelocity=MAX_VELOCITY,
        )


def required_duration(start, target, requested):
    return max(requested, 1.875 * np.max(np.abs(target - start)) / MAX_VELOCITY)


def settle_robots(targets):
    for _ in range(SETTLE_MAX_STEPS):
        for robot, q in targets:
            command_joints(robot, q)
        step()
        if all(
            np.linalg.norm(get_joints(robot) - q) < SETTLE_TOLERANCE
            for robot, q in targets
        ):
            break
    for robot, q in targets:
        error = np.linalg.norm(get_joints(robot) - q)
        print(f"Robot {robot_name(robot)} joint error: {error:.4f} rad")
        if error > 0.20:
            raise RuntimeError(f"Robot {robot_name(robot)} failed to reach target")


def move_joints(robot, target, duration=MOVE_TIME):
    start = get_joints(robot)
    target = np.asarray(target, dtype=float)
    duration = required_duration(start, target, duration)
    steps = max(1, int(duration / DT))
    for k in range(steps):
        command_joints(robot, start + quintic((k + 1) / steps) * (target - start))
        step()
    settle_robots([(robot, target)])


def move_both(target_a, target_b):
    start_a, start_b = get_joints(robot_a), get_joints(robot_b)
    target_a, target_b = np.asarray(target_a), np.asarray(target_b)
    if not validate_dual_path(start_a, target_a, start_b, target_b):
        print("Simultaneous path rejected; using sequential approach.")
        move_joints(robot_a, target_a)
        move_joints(robot_b, target_b)
        return
    duration = max(
        required_duration(start_a, target_a, MOVE_TIME),
        required_duration(start_b, target_b, MOVE_TIME),
    )
    steps = max(1, int(duration / DT))
    for k in range(steps):
        s = quintic((k + 1) / steps)
        command_joints(robot_a, start_a + s * (target_a - start_a))
        command_joints(robot_b, start_b + s * (target_b - start_b))
        step()
    settle_robots([(robot_a, target_a), (robot_b, target_b)])


def move_pose(robot, position, orientation):
    move_joints(robot, calculate_ik(robot, position, orientation))


def move_tcp(robot, position, orientation, tcp):
    move_pose(robot, wrist_for_tcp(position, orientation, tcp), orientation)


# ============================================================
# PICKUP AND HANDOFF — KEEP EXISTING BEHAVIOR
# ============================================================

def create_object(object_type, position):
    if object_type == "cube":
        collision = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[CUBE_SIZE / 2] * 3
        )
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[CUBE_SIZE / 2] * 3,
            rgbaColor=[0.95, 0.20, 0.15, 1],
        )
    elif object_type == "cylinder":
        collision = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=CYLINDER_RADIUS, height=CYLINDER_HEIGHT
        )
        visual = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=CYLINDER_RADIUS,
            length=CYLINDER_HEIGHT,
            rgbaColor=[0.95, 0.70, 0.10, 1],
        )
    else:
        raise ValueError(f"Unsupported object type: {object_type}")
    body = p.createMultiBody(
        baseMass=0.2,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=list(position),
    )
    p.changeDynamics(
        body,
        -1,
        lateralFriction=1.2,
        spinningFriction=0.05,
        rollingFriction=0.01,
        restitution=0.0,
    )
    for item in [robot_a, robot_b, gripper_a, suction_b]:
        for link in range(-1, p.getNumJoints(item)):
            p.setCollisionFilterPair(item, body, link, -1, 0)
    return body


def find_pickup_position():
    for _ in range(100):
        position = np.array([
            random.uniform(-1.12, -0.98),
            random.uniform(-0.08, 0.08),
            OBJECT_Z,
        ])
        approach = wrist_for_tcp(position + [0, 0, 0.20], DOWN, GRIPPER_TCP)
        pickup = wrist_for_tcp(position, DOWN, GRIPPER_TCP)
        try:
            q = calculate_ik(robot_a, approach, DOWN, quick=True)
            calculate_ik(robot_a, pickup, DOWN, reference=q, quick=True)
            return position
        except RuntimeError:
            continue
    raise RuntimeError("Could not find valid pickup position")


HANDOFF_ORIENTATIONS = [
    p.getQuaternionFromEuler([0, 0, 0]),
    p.getQuaternionFromEuler([0, 0, math.pi / 2]),
    p.getQuaternionFromEuler([0, math.pi / 2, 0]),
    p.getQuaternionFromEuler([0, -math.pi / 2, 0]),
]


def find_handoff(relative_a, object_type):
    print("Searching for reachable handoff...")
    positions = [
        PREFERRED_HANDOFF,
        PREFERRED_HANDOFF + [0, -0.10, 0],
        PREFERRED_HANDOFF + [0.10, 0, 0],
        PREFERRED_HANDOFF + [0, 0, -0.10],
    ]
    positions += [
        np.array([x, y, z])
        for x in [-0.20, -0.10, 0.0, 0.10]
        for y in [0.0, 0.10, 0.20]
        for z in [0.65, 0.75]
    ]
    checked = 0
    for position in positions:
        for orientation in HANDOFF_ORIENTATIONS:
            checked += 1
            if not predicted_handoff_allows_overhead(orientation, object_type):
                # In particular, reject side-wall suction of a cylinder.
                continue
            a_wp, a_wq = wrist_for_object_pose(position, orientation, *relative_a)
            try:
                calculate_ik(robot_a, a_wp, a_wq, quick=False)
                contact = position + np.array([CUBE_SIZE / 2, 0, 0])
                b_wp = wrist_for_tcp(contact, SUCTION_SIDE, SUCTION_TCP)
                b_q = calculate_ik(robot_b, b_wp, SUCTION_SIDE, quick=False)
                pre_wp = wrist_for_tcp(
                    contact + PREHANDOFF_OFFSET, SUCTION_SIDE, SUCTION_TCP
                )
                calculate_ik(
                    robot_b, pre_wp, SUCTION_SIDE, reference=b_q, quick=False
                )
                print("\nHANDOFF FOUND")
                print("Position:", np.round(position, 4))
                print("Candidates checked:", checked)
                return position, orientation
            except RuntimeError:
                continue
    raise RuntimeError(f"No reachable handoff after {checked} candidates")


# ============================================================
# COLLISION-AWARE, MULTI-SEED PLACEMENT IK
# ============================================================

# The old solver picked one valid FK solution and tested it for collision
# *afterwards*.  For all eight attempts that solution drove link 1 or 3
# into Table B.  We now test multiple distinct solutions at each target.
SEED_PRESETS = [
    np.zeros(7),
    np.array([0, 0.5, 0, -1.0, 0, 0.7, 0]),
    np.array([0, -0.5, 0, -1.0, 0, 0.7, 0]),
    np.array([0.7, 0.3, 0.0, -1.1, 0.0, 0.7, 0]),
    np.array([-0.7, 0.3, 0.0, -1.1, 0.0, 0.7, 0]),
    np.array([1.1, -0.5, 0.2, -1.2, 0.0, 0.6, 0]),
    np.array([-1.1, -0.5, -0.2, -1.2, 0.0, 0.6, 0]),
    np.array([0.5, 0.8, -0.5, -1.5, 0.2, 1.0, 0]),
    np.array([-0.5, 0.8, 0.5, -1.5, -0.2, 1.0, 0]),
]


def record_rejection(reason):
    # Group contacts by link, but retain a real measured contact distance.
    if "distance=" in reason:
        group = reason.split(" distance=")[0]
        try:
            distance = float(reason.split("distance=")[-1].replace("m", ""))
            previous = PLACEMENT_COLLISION_EXAMPLES.get(group)
            if previous is None or distance < previous:
                PLACEMENT_COLLISION_EXAMPLES[group] = distance
        except ValueError:
            pass
        reason = group
    PLACEMENT_REJECTIONS[reason] += 1


def placement_ik_candidates(
    position,
    orientation,
    reference,
    relative_b,
    object_type,
    deadline,
    allow_place_contact=False,
    seed_count=8,
    max_solutions=3,
):
    """Return diverse, collision-free configurations, not merely FK solutions."""
    ghost = ik_robot_b
    lower, upper = JOINT_LIMITS[robot_b]
    current = get_joints(robot_b)
    seeds = [reference, current]
    seeds.extend(IK_SEED_CACHE["B"][:4])
    seeds.extend(SEED_PRESETS)
    unique = []
    for seed in seeds:
        seed = np.clip(np.asarray(seed, dtype=float), lower, upper)
        if any(np.linalg.norm(seed - prev) < 0.08 for prev in unique):
            continue
        unique.append(seed)
    results = []
    for seed in unique[:seed_count]:
        if time.perf_counter() >= deadline:
            break
        set_ghost_joints(ghost, seed)
        solution = p.calculateInverseKinematics(
            bodyUniqueId=ghost,
            endEffectorLinkIndex=END_LINK,
            targetPosition=np.asarray(position).tolist(),
            targetOrientation=list(orientation),
            lowerLimits=lower.tolist(),
            upperLimits=upper.tolist(),
            jointRanges=(upper - lower).tolist(),
            restPoses=seed.tolist(),
            maxNumIterations=FULL_IK_ITERATIONS,
            residualThreshold=1e-5,
            physicsClientId=ik_client,
        )
        q = np.asarray(solution[:JOINT_COUNT], dtype=float)
        if not np.all(np.isfinite(q)):
            record_rejection("IK/non-finite")
            continue
        if np.any(q < lower - 1e-4) or np.any(q > upper + 1e-4):
            record_rejection("IK/joint limits")
            continue
        pe, oe = validate_fk(ghost, q, position, orientation)
        if pe > PLACEMENT_POSITION_TOLERANCE or oe > PLACEMENT_ORIENTATION_TOLERANCE:
            record_rejection("IK/FK tolerance")
            continue
        if any(np.linalg.norm(q - prev) < 0.12 for prev in results):
            continue
        valid, reason = configuration_valid(
            robot_b,
            q,
            relative_pose=relative_b,
            object_type=object_type,
            allow_place_contact=allow_place_contact,
        )
        if not valid:
            record_rejection(reason)
            continue
        results.append(q)
        if len(results) >= max_solutions:
            break
    return sorted(results, key=lambda q: np.linalg.norm(q - reference))


def waypoint_poses(current_pos, current_ori, target_pos):
    """Clearance waypoints, with the original carried-object orientation."""
    midway = (np.asarray(current_pos) + np.asarray(target_pos)) / 2
    return [
        (np.array([midway[0], midway[1], max(midway[2], 0.80)]), current_ori),
        (np.array([0.35, 0.00, 0.80]), current_ori),
        (np.array([0.55, 0.00, 0.80]), current_ori),
        (np.array([0.65, -0.05, 0.75]), current_ori),
    ]


def transport_path(current, approach, relative_b, body, object_type, deadline):
    okay, reason = validate_joint_path(
        robot_b, current, approach,
        relative_pose=relative_b, object_type=object_type, samples=14,
    )
    if okay:
        return [approach]
    record_rejection("transport/direct " + reason)
    current_pos, current_ori = get_object_pose(body)
    target_pos, _ = ghost_object_at_joints(approach, relative_b)
    for pos, ori in waypoint_poses(current_pos, current_ori, target_pos):
        if time.perf_counter() >= deadline:
            break
        wp, wq = wrist_for_object_pose(pos, ori, *relative_b)
        q_candidates = placement_ik_candidates(
            wp, wq, current, relative_b, object_type,
            deadline, seed_count=4, max_solutions=2,
        )
        for wp_joints in q_candidates:
            leg1, _ = validate_joint_path(
                robot_b, current, wp_joints,
                relative_pose=relative_b, object_type=object_type, samples=10,
            )
            if not leg1:
                continue
            leg2, _ = validate_joint_path(
                robot_b, wp_joints, approach,
                relative_pose=relative_b, object_type=object_type, samples=10,
            )
            if leg2:
                return [wp_joints, approach]
    return None


def ghost_object_at_joints(joints, relative_b):
    set_ghost_joints(ik_robot_b, joints)
    return ghost_object_pose(ik_robot_b, relative_b)


def vertical_segment_valid(
    start_q,
    end_q,
    relative_b,
    object_type,
    center_xy,
    reference_orientation,
    allow_bottom_contact=False,
    ascending=True,
):
    """Check arm/tool/objects AND near-constant XY over an IK joint segment."""
    prev_height = None
    for index, t in enumerate(np.linspace(0.0, 1.0, VERTICAL_SEGMENT_SAMPLES)):
        q = np.asarray(start_q) + quintic(t) * (
            np.asarray(end_q) - np.asarray(start_q)
        )
        # When planning bottom-to-top, table contact is allowed only at the
        # beginning. The executed descending segment is the reverse.
        near_bottom = (
            allow_bottom_contact and index <= 3
            if ascending else allow_bottom_contact and index >= VERTICAL_SEGMENT_SAMPLES - 4
        )
        okay, reason = configuration_valid(
            robot_b, q,
            relative_pose=relative_b,
            object_type=object_type,
            allow_place_contact=near_bottom,
        )
        if not okay:
            return False, reason
        obj_pos, obj_ori = ghost_object_at_joints(q, relative_b)
        state = p.getLinkState(
            ik_robot_b, END_LINK, computeForwardKinematics=True,
            physicsClientId=ik_client,
        )
        if not overhead_pose_ok(
            state[4], state[5], obj_pos, OVERHEAD_ACTUAL_MAX_TILT
        ):
            return False, "suction tool no longer overhead during vertical motion"
        drift_xy = float(np.linalg.norm(obj_pos[:2] - center_xy))
        if drift_xy > VERTICAL_XY_TOLERANCE:
            return False, f"vertical XY drift {drift_xy:.3f}m"
        rotation = orientation_error(obj_ori, reference_orientation)
        if rotation > VERTICAL_ORIENTATION_TOLERANCE:
            return False, f"vertical object rotation {rotation:.3f}rad"
        if prev_height is not None:
            if ascending and obj_pos[2] < prev_height - 0.004:
                return False, "vertical segment goes downward during planned lift"
            if not ascending and obj_pos[2] > prev_height + 0.004:
                return False, "vertical segment goes upward during planned lowering"
        prev_height = obj_pos[2]
    return True, ""


def plan_vertical_column(
    final_q,
    final_pos,
    final_ori,
    desired_orientation,
    relative_b,
    object_type,
    approach_height,
    deadline,
    seed_count,
):
    """Plan from table upward, return descending object-space trajectories.

    Building bottom-up lets IK stay on the same elbow solution as the known
    collision-free release pose. On execution we reverse the validated route.
    """
    count = max(2, int(math.ceil(approach_height / VERTICAL_WAYPOINT_SPACING)))
    offsets = np.linspace(0.0, approach_height, count + 1)
    beams = [[np.asarray(final_q, dtype=float)]]
    reference_xy = np.asarray(final_pos[:2], dtype=float)

    for offset in offsets[1:]:
        obj_pos = np.asarray(final_pos) + np.array([0.0, 0.0, float(offset)])
        wp, wq = wrist_for_object_pose(obj_pos, desired_orientation, *relative_b)
        extended = []
        for path in beams:
            if time.perf_counter() >= deadline:
                break
            prev_q = path[-1]
            candidates = placement_ik_candidates(
                wp, wq, prev_q, relative_b, object_type,
                deadline,
                seed_count=min(max(seed_count, 5), 8),
                max_solutions=3,
            )
            for candidate_q in candidates:
                valid, reason = vertical_segment_valid(
                    prev_q, candidate_q, relative_b, object_type,
                    reference_xy, final_ori,
                    allow_bottom_contact=(offset == offsets[1]),
                    ascending=True,
                )
                if valid:
                    extended.append(path + [candidate_q])
                else:
                    record_rejection("vertical/" + reason)
        if not extended:
            record_rejection(f"vertical/no valid IK branch at +{offset:.3f}m")
            return []
        # Keep the branches that move the arm least between neighboring levels.
        extended.sort(key=lambda seq: sum(
            np.linalg.norm(seq[k] - seq[k-1])
            for k in range(1, len(seq))
        ))
        beams = extended[:VERTICAL_BEAM_WIDTH]

    return [list(reversed(path)) for path in beams]


def try_placement(
    target,
    object_orientation,
    current,
    relative_b,
    body,
    object_type,
    deadline,
    seed_count,
):
    final_wp, final_wq = wrist_for_object_pose(
        target, object_orientation, *relative_b
    )
    if not overhead_pose_ok(
        final_wp, final_wq, target, OVERHEAD_TARGET_MAX_TILT
    ):
        record_rejection("final/suction tool not above object")
        return None
    final_solutions = placement_ik_candidates(
        final_wp, final_wq, current, relative_b, object_type, deadline,
        allow_place_contact=True, seed_count=seed_count, max_solutions=3,
    )
    if not final_solutions:
        return None
    for final_q in final_solutions:
        if time.perf_counter() >= deadline:
            break
        final_pos, final_ori = ghost_object_at_joints(final_q, relative_b)
        set_ghost_joints(ik_robot_b, final_q)
        wrist_state = p.getLinkState(
            ik_robot_b, END_LINK, computeForwardKinematics=True,
            physicsClientId=ik_client,
        )
        if not overhead_pose_ok(
            wrist_state[4], wrist_state[5], final_pos, OVERHEAD_ACTUAL_MAX_TILT
        ):
            record_rejection("final/actual suction tool not above object")
            continue
        if np.linalg.norm(final_pos[:2] - target[:2]) > 0.018:
            record_rejection("final/object XY error")
            continue
        bottom = final_pos[2] - object_vertical_half_extent(object_type, final_ori)
        if abs(bottom - TABLE_HEIGHT) > 0.015:
            record_rejection("final/object height")
            continue
        if not stable_orientation(object_type, final_ori):
            record_rejection("final/object tilted")
            continue
        for height in (0.16, 0.24, 0.32):
            if time.perf_counter() >= deadline:
                break
            columns = plan_vertical_column(
                final_q, final_pos, final_ori, object_orientation,
                relative_b, object_type, height, deadline, seed_count,
            )
            for descent in columns:
                # descent is [above_q, ..., final_q], with the object
                # tracking a vertical column along every short segment.
                above_q = descent[0]
                approach_path = transport_path(
                    current, above_q, relative_b, body, object_type, deadline
                )
                if approach_path is None:
                    continue
                return {
                    "position": target.copy(),
                    "orientation": object_orientation,
                    "path": approach_path + descent[1:],
                    "transport_path": approach_path,
                    "vertical_descent": descent,
                    "path_type": (
                        "direct+vertical" if len(approach_path) == 1
                        else "waypoint+vertical"
                    ),
                    "approach_height": height,
                }
    return None


def find_place(relative_b, body, object_type, slot_index):
    start = time.perf_counter()
    deadline = start + PLACEMENT_PLANNING_BUDGET
    PLACEMENT_REJECTIONS.clear()
    PLACEMENT_COLLISION_EXAMPLES.clear()
    current = get_joints(robot_b)
    target = placement_target(slot_index, object_type)
    print(f"Planning stable {object_type} placement in slot {slot_index + 1}")
    print("Preferred object center:", np.round(target, 4))
    print("Mandatory approach: suction from ABOVE, object moving vertically")
    # Only orientations where the suction tool itself points DOWN and its
    # wrist is ABOVE the object are permitted. The prior planner ranked
    # orientations by proximity to the SIDE-facing handoff wrist, which
    # accidentally made a sideways suction placement the preferred result.
    orientations = overhead_placement_orientations(
        relative_b, object_type, target
    )
    print(
        "Overhead-compatible stable orientations:", len(orientations),
        "(side-entry placements are prohibited)",
    )
    if not orientations:
        raise RuntimeError(
            "No upright top-down placement is compatible with the current "
            "suction grasp. This means the handoff attached to the wrong "
            "face/end cap; refusing a sideways placement."
        )
    # Keep 15-cm Y-spacing and let X shift slightly *within the table*.
    # First use the original successful cube location (x=1.12).
    x_offsets = [0.0, -0.04, 0.04]
    checked = 0
    # Quick pass: try a few distinct cube faces and a few IK seeds.
    # Full pass: try all 24 cube rotations (8 for cylinder), more seeds.
    passes = [
        (x_offsets[:1], orientations[:8], 5),
        (x_offsets, orientations, 14),
    ]
    for xs, candidates, nseeds in passes:
        for dx in xs:
            for orientation in candidates:
                if time.perf_counter() >= deadline:
                    break
                checked += 1
                position = target + np.array([dx, 0, 0])
                # Ensure entire object footprint stays on the table.
                # For the rotated cube, use the conservative bounding radius.
                margin = object_horizontal_radius(object_type)
                if abs(position[0] - PLACE_TABLE_X) + margin > PLACE_TABLE_HALF[0]:
                    continue
                if abs(position[1]) + margin > PLACE_TABLE_HALF[1]:
                    continue
                result = try_placement(
                    position,
                    orientation,
                    current,
                    relative_b,
                    body,
                    object_type,
                    deadline,
                    seed_count=nseeds,
                )
                if result is not None:
                    duration = time.perf_counter() - start
                    print("COLLISION-FREE PLACEMENT FOUND")
                    print("Checked orientations/positions:", checked)
                    print("Path:", result["path_type"])
                    print("Position:", np.round(result["position"], 4))
                    print(f"Placement search: {duration:.3f} s")
                    for q in result["path"]:
                        remember_ik(robot_b, q)
                    return result
    print("\nPLACEMENT REJECTION SUMMARY")
    for reason, count in PLACEMENT_REJECTIONS.most_common(10):
        depth = PLACEMENT_COLLISION_EXAMPLES.get(reason)
        extra = f" (worst distance={depth:+.3f}m)" if depth is not None else ""
        print(f"  {count}x {reason}{extra}")
    duration = time.perf_counter() - start
    print(f"Planning search elapsed: {duration:.3f} s")
    raise RuntimeError(
        "No collision-free stable placement found. Object remains attached. "
        "Review the logged collision links/distances; do not disable arm/table collisions."
    )


# ============================================================
# ROBOT B RETREAT / PLACEMENT VALIDATION
# ============================================================

def retreat_robot_b(body, relative_b):
    current_pos, current_ori = get_object_pose(body)
    current_pos = np.asarray(current_pos)
    for offset in [
        [0.05, 0, 0], [0.10, 0, 0], [0.05, 0, 0.05],
        [0, 0, 0.05], [0, -0.05, 0], [0, 0.05, 0],
    ]:
        wp, wq = wrist_for_object_pose(
            current_pos + np.asarray(offset), current_ori, *relative_b
        )
        try:
            q = calculate_ik(robot_b, wp, wq, quick=True)
            move_joints(robot_b, q)
            return
        except RuntimeError:
            continue
    raise RuntimeError("Robot B could not retreat")


def verify_release_pose(body, object_type, target):
    position, orientation = get_object_pose(body)
    position = np.asarray(position)
    xy_error = np.linalg.norm(position[:2] - target[:2])
    bottom = position[2] - object_vertical_half_extent(object_type, orientation)
    h_error = abs(bottom - TABLE_HEIGHT)
    if xy_error > 0.028:
        raise RuntimeError(f"Release XY error too large: {xy_error:.3f} m")
    if h_error > 0.016:
        raise RuntimeError(f"Release height error too large: {h_error:.3f} m")
    if not stable_orientation(object_type, orientation):
        raise RuntimeError(f"Unsafe {object_type} orientation; release cancelled")
    wp, wq = get_wrist_pose(robot_b)
    if not overhead_pose_ok(wp, wq, position, OVERHEAD_ACTUAL_MAX_TILT):
        raise RuntimeError(
            "Suction tool is beside the object, not above it; release cancelled"
        )
    tilt = math.degrees(math.acos(np.clip(suction_down_alignment(wq), -1, 1)))
    print(
        f"Release validated: XY={xy_error:.4f}m, "
        f"height={h_error:.4f}m, suction tilt={tilt:.1f}deg (TOP-DOWN)"
    )


def verify_settled_object(body, object_type, target):
    position, orientation = get_object_pose(body)
    position = np.asarray(position)
    xy_error = np.linalg.norm(position[:2] - target[:2])
    if xy_error > 0.04:
        raise RuntimeError(f"Placed {object_type} shifted {xy_error:.3f} m")
    if not stable_orientation(object_type, orientation, tolerance=0.25):
        raise RuntimeError(f"Placed {object_type} tipped over")
    bottom = position[2] - object_vertical_half_extent(object_type, orientation)
    if bottom < TABLE_HEIGHT - 0.02:
        raise RuntimeError(f"Placed {object_type} fell below table")


# ============================================================
# FULL TRANSFER
# ============================================================

home_a = get_joints(robot_a)
home_b = get_joints(robot_b)


def transfer_object(body, object_type, slot_index):
    start = time.perf_counter()
    interaction = ObjectInteraction(robot_a, robot_b, body)
    pick_pos, _ = get_object_pose(body)
    pick_pos = np.asarray(pick_pos)
    print(f"\nPicking {object_type.upper()} at {np.round(pick_pos, 4)}")

    print("\nSTEP 1: Robot A approaching")
    move_tcp(robot_a, pick_pos + [0, 0, 0.20], DOWN, GRIPPER_TCP)
    print("\nSTEP 2: Robot A lowering")
    move_tcp(robot_a, pick_pos, DOWN, GRIPPER_TCP)
    print("\nSTEP 3: Robot A grasping")
    if not interaction.robot_a_grasp():
        raise RuntimeError("Robot A grasp failed")
    simulate(30)
    relative_a = relative_object_pose(robot_a, body)

    print("\nSTEP 4: Planning handoff")
    (handoff_pos, handoff_ori), elapsed = timed(
        "Handoff planning", find_handoff, relative_a, object_type
    )
    TIMINGS["handoff_planning"].append(elapsed)

    print("\nSTEP 5: Robot A lifting")
    current_ori = get_object_pose(body)[1]
    lift_wp, lift_wq = wrist_for_object_pose(
        pick_pos + [0, 0, 0.25], current_ori, *relative_a
    )
    move_pose(robot_a, lift_wp, lift_wq)

    print("\nSTEP 6: Both robots approach handoff")
    a_wp, a_wq = wrist_for_object_pose(handoff_pos, handoff_ori, *relative_a)
    contact = handoff_pos + np.array([CUBE_SIZE / 2, 0, 0])
    precontact = contact + PREHANDOFF_OFFSET
    b_wp = wrist_for_tcp(precontact, SUCTION_SIDE, SUCTION_TCP)
    move_both(
        calculate_ik(robot_a, a_wp, a_wq),
        calculate_ik(robot_b, b_wp, SUCTION_SIDE),
    )

    print("\nSTEP 7: Robot B final approach")
    actual_pos = np.asarray(get_object_pose(body)[0])
    move_tcp(
        robot_b,
        actual_pos + np.array([CUBE_SIZE / 2, 0, 0]),
        SUCTION_SIDE,
        SUCTION_TCP,
    )

    print("\nSTEP 8: Transfer to Robot B")
    if not interaction.robot_b_grasp():
        raise RuntimeError("Robot B grasp failed")
    simulate(30)
    relative_b = relative_object_pose(robot_b, body)

    print("\nSTEP 9: Robot A returns home")
    move_joints(robot_a, home_a)
    print("\nSTEP 10: Robot B retreats")
    retreat_robot_b(body, relative_b)

    print("\nSTEP 11: Plan collision-free placement")
    placement, elapsed = timed(
        "Placement planning", find_place, relative_b, body, object_type, slot_index
    )
    TIMINGS["placement_planning"].append(elapsed)

    print("\nSTEP 12: Robot B transports above the placement slot")
    for q in placement["transport_path"]:
        move_joints(robot_b, q)

    print("\nSTEP 13: Robot B lowers VERTICALLY with suction pointing DOWN")
    column_xy = np.asarray(
        ghost_object_at_joints(placement["vertical_descent"][-1], relative_b)[0][:2]
    )
    for i, q in enumerate(placement["vertical_descent"][1:], 1):
        move_joints(robot_b, q, duration=VERTICAL_MOVE_TIME)
        actual, _ = get_object_pose(body)
        xy_error = float(np.linalg.norm(np.asarray(actual[:2]) - column_xy))
        print(f"  Vertical waypoint {i}: XY drift {xy_error:.3f}m")
        if xy_error > 0.030:
            raise RuntimeError(
                "Robot B departed from its vertical placement column; "
                "object remains attached"
            )
        wp, wq = get_wrist_pose(robot_b)
        if not overhead_pose_ok(
            wp, wq, np.asarray(actual), OVERHEAD_ACTUAL_MAX_TILT
        ):
            raise RuntimeError(
                "Robot B suction tool tilted sideways while lowering; "
                "object remains attached"
            )

    print("\nSTEP 14: Validate placement and release")
    verify_release_pose(body, object_type, placement["position"])
    if not interaction.release_object(robot_b):
        raise RuntimeError("Robot B release failed")

    # The original code went directly home after release, which can swing
    # the suction arm sideways through the just-placed object or its neighbors.
    # Retract the SAME vertical column before any sideways joint movement.
    print("\nSTEP 15: Robot B retracts VERTICALLY before going home")
    for i, q in enumerate(reversed(placement["vertical_descent"][:-1]), 1):
        move_joints(robot_b, q, duration=VERTICAL_MOVE_TIME)
        print(f"  Vertical retract waypoint {i}")

    simulate(120)
    verify_settled_object(body, object_type, placement["position"])

    final_position, _ = get_object_pose(body)
    PLACED_OBJECTS.append({
        "body": body,
        "type": object_type,
        "slot": slot_index,
        "position": np.asarray(final_position),
    })
    print(f"Placed {object_type} at {np.round(final_position, 4)}")

    print("\nSTEP 16: Robot B returns home from overhead")
    move_joints(robot_b, home_b)
    elapsed = time.perf_counter() - start
    TIMINGS["transfer_total"].append(elapsed)
    print(f"\nTRANSFER COMPLETE: {elapsed:.3f} s")


# ============================================================
# MAIN
# ============================================================

p.resetDebugVisualizerCamera(
    cameraDistance=3.3,
    cameraYaw=45,
    cameraPitch=-35,
    cameraTargetPosition=[0, 0, 0.45],
)


def print_summary():
    print("\n================================")
    print("FINAL PERFORMANCE SUMMARY")
    print("================================")
    print("Successfully placed:", len(PLACED_OBJECTS), "objects")
    for name, values in TIMINGS.items():
        if values:
            print(
                f"{name}: average {np.mean(values):.3f} s, "
                f"total {np.sum(values):.3f} s"
            )
    for item in PLACED_OBJECTS:
        print(
            f"Slot {item['slot'] + 1}: {item['type']:8s} "
            f"{np.round(item['position'], 4)}"
        )


def main():
    print("\n================================")
    print("ALTERNATING OBJECT PLACEMENT")
    print("================================")
    print("\nPLACEMENT PLAN")
    for i, shape in enumerate(OBJECT_SEQUENCE):
        print(f"Slot {i + 1}: {shape.upper():8s} {np.round(placement_slot(i), 3)}")
    for index, object_type in enumerate(OBJECT_SEQUENCE):
        print("\n================================")
        print(f"OBJECT {index + 1}: {object_type.upper()}")
        print("================================")
        body = create_object(object_type, find_pickup_position())
        simulate(30)
        try:
            transfer_object(body, object_type, index)
        except RuntimeError as error:
            print("\nTRANSFER FAILED:", error)
            break
    print_summary()


try:
    main()
except KeyboardInterrupt:
    print("\nSimulation interrupted")
finally:
    print("\nSimulation remains open. Press Ctrl+C to exit.")
    try:
        while p.isConnected(physics_client):
            step()
    except KeyboardInterrupt:
        pass
    if p.isConnected(physics_client):
        p.disconnect(physics_client)
    if p.isConnected(ik_client):
        p.disconnect(ik_client)
