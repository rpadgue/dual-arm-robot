"""Four-object dual-arm conveyor transfer using our own damped-least-squares IK.

Robot A picks up cubes and cylinders from Conveyor A and hands them to Robot B.
Robot B places them on Conveyor B while Robot A starts the next pickup.
The robots then reverse the process and return all four objects to Conveyor A.
The PyBullet simulation handles physics and forward kinematics, not IK.
The belts move objects with scripted paths and grasps use fixed constraints.

Keep end_effectors.py and object_interaction.py in the same folder.
Run: python3 Robot_Final.py
Use --direct for headless mode or --single for a one-object test.
Use --forward-only to omit the return trip if you need to compare speed.\nUse --standby-test to check Robot A's pickup position without objects.
Use --reverse-standby-test to check Robot B's pickup position without objects.
Use --ik-self-test to check both robot IK solvers without moving objects.
Use 1-5 or C in the simulation window to switch camera views.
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


OBJECT_SEQUENCE = ["cube", "cylinder", "cube", "cylinder"]
CYLINDER_RADIUS = 0.05
CYLINDER_HEIGHT = 0.10
MAX_OBJECTS = 1 if "--single" in sys.argv else len(OBJECT_SEQUENCE)
OBJECT_SEPARATION = 0.16


BELT_CENTER = np.array([-1.75, 0.0])
BELT_B_CENTER = np.array([1.75, 0.0])
BELT_RADIUS_X = 0.64
BELT_RADIUS_Y = 0.76
BELT_ANGULAR_SPEED = 1.10
BELT_HALF_EXTENTS = [0.72, 0.84, TABLE_HEIGHT / 2]
BELT_TILE_COUNT = 100
BELT_VISUAL_UPDATE_EVERY = 4


TRACK_WINDOW_X = 0.14
TRACK_WINDOW_Y = 0.24
TRACK_FOLLOW_GAIN = 0.20
TRACK_MAX_SHIFT = 0.045
TRACK_LOCK_RADIUS = 0.11
TRACK_MAX_PASSES = 2
TRACK_CAPTURE_MAX_ERROR = 0.022
FIXED_PICKUP_MODE = "--fixed-pickup" in sys.argv


MAX_DESTINATION_SNAP = 0.035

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


ROBOT_ROBOT_CLEARANCE = 0.025


PREHANDOFF_OFFSET = np.array([0.12, 0, 0])

PRINT_COLLISION_SUMMARY = True


TIMINGS = defaultdict(float)


PLACEMENT_HINTS = {
    ("B", "cube"): {
        "position": PREFERRED_PLACE.copy(),
        "orientation": PLACE_ORIENTATIONS[6],
        "height": 0.12,
    },
}


IK_SEED_CACHE = {
    robot_key: []
    for robot_key in ["A", "B"]
}


#The custom solver uses a damped least-squares Jacobian update.
IK_DAMPING = 0.075
IK_ORIENTATION_WEIGHT = 0.70
IK_MAX_STEP_RAD = 0.17
IK_MAX_ITERATIONS = 150
IK_QUICK_ITERATIONS = 55
IK_POSITION_TOLERANCE = 0.006
IK_ORIENTATION_TOLERANCE = 0.045
IK_ACCEPT_POSITION = 0.028
IK_ACCEPT_ORIENTATION = 0.19
IK_POSITION_GAIN = 0.92
IK_SECONDARY_GAIN = 0.015
IK_NUMERIC_EPS = 1e-5


IK_USE_NUMERIC_JACOBIAN = {}
JOINT_LOCAL_AXES = {}


DIRECT_MODE = "--direct" in sys.argv
physics_client = p.connect(p.DIRECT if DIRECT_MODE else p.GUI)

p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(DT)
p.setRealTimeSimulation(0)

p.loadURDF("plane.urdf")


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


#Change the PyBullet view without restarting the simulation.
def switch_camera(view_key):
    global CURRENT_CAMERA
    if DIRECT_MODE or view_key not in CAMERA_PRESETS:
        return
    label, settings = CAMERA_PRESETS[view_key]
    p.resetDebugVisualizerCamera(physicsClientId=physics_client, **settings)
    CURRENT_CAMERA = view_key
    print(f"[CAMERA] {view_key}: {label}", flush=True)


#Read the camera shortcuts from the PyBullet window.
def poll_camera_controls():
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


platform_collision = p.createCollisionShape(
    p.GEOM_BOX, halfExtents=BELT_HALF_EXTENTS
)


#Build a static belt platform with moving visual markers.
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


elapsed = 0.0
step_counter = 0
SOURCE_LOADS = {}
DESTINATION_LOADS = []
ACTIVE_PICKUP = None
ACTIVE_PICKUP_BELT = None
READY_PICKUP = None
PICKUP_FAILURE = None
PICKUP_COMPLETION_COUNT = 0


#Calculate an object's point along an oval belt.
def ellipse_path(center, phase, height=CUBE_Z):
    return np.array([
        center[0] + BELT_RADIUS_X * math.cos(phase),
        center[1] + BELT_RADIUS_Y * math.sin(phase),
        height,
    ])


#Return a position on Conveyor A for the starting loads.
def source_path(t, phase_offset=0.0):
    return ellipse_path(BELT_CENTER, BELT_ANGULAR_SPEED * t + phase_offset)


#Animate the belt markers along the oval paths.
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


#Advance the pickup task, conveyor loads, and physics together.
def step():
    global elapsed, step_counter, ACTIVE_PICKUP, ACTIVE_PICKUP_BELT, READY_PICKUP
    global PICKUP_FAILURE, PICKUP_COMPLETION_COUNT

    if not DIRECT_MODE and step_counter % BELT_VISUAL_UPDATE_EVERY == 0:
        poll_camera_controls()
    if ACTIVE_PICKUP is not None:
        try:
            next(ACTIVE_PICKUP)
        except StopIteration as finished:
            READY_PICKUP = finished.value
            ACTIVE_PICKUP = None
            ACTIVE_PICKUP_BELT = None
            PICKUP_COMPLETION_COUNT += 1
        except (RuntimeError, p.error) as error:
            PICKUP_FAILURE = error
            ACTIVE_PICKUP = None
            ACTIVE_PICKUP_BELT = None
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


    p.stepSimulation()
    elapsed += DT
    step_counter += 1


#Advance the simulation by a requested number of frames.
def simulate(steps=30):
    for _ in range(steps):
        step()


#Convert a robot body ID into its display label.
def robot_name(robot):
    return "A" if robot == robot_a else "B"


#Smooth joint travel with a zero-velocity start and finish.
def quintic(t):
    t = np.clip(t, 0.0, 1.0)
    return 6 * t**5 - 15 * t**4 + 10 * t**3


#Record the CPU time spent on a planning or movement operation.
def timed(label, function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    seconds = time.perf_counter() - start
    TIMINGS[label] += seconds
    print(f"{label}: {seconds:.3f} seconds", flush=True)
    return result


#Read the seven actual joint angles from the simulation.
def get_joints(robot):

    return np.array([
        p.getJointState(robot, j)[0]
        for j in range(JOINT_COUNT)
    ])


#Read the end-effector link position and orientation.
def get_wrist_pose(robot):

    state = p.getLinkState(
        robot,
        END_LINK,
        computeForwardKinematics=True
    )

    return state[4], state[5]


#Read the current pose of either object shape.
def get_cube_pose(cube):
    return p.getBasePositionAndOrientation(cube)


#Read the joint limits from the KUKA model.
def get_limits(robot):

    lower = []
    upper = []

    for j in range(JOINT_COUNT):
        info = p.getJointInfo(robot, j)
        lower.append(info[8])
        upper.append(info[9])

    return np.array(lower), np.array(upper)


#Measure the angular difference between two quaternions.
def orientation_error(q1, q2):

    dot = abs(np.dot(q1, q2))
    dot = np.clip(dot, -1.0, 1.0)

    return 2 * np.arccos(dot)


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


#Set the copy of the robot used for offline IK planning.
def set_ghost_joints(ghost, joints):

    for j in range(JOINT_COUNT):
        p.resetJointState(
            ghost,
            j,
            float(joints[j]),
            physicsClientId=ik_client
        )


#Check where the planned joints actually place the wrist.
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


#Keep recent IK solutions as useful starting guesses.
def remember_ik(robot, angles):

    key = robot_name(robot)
    cache = IK_SEED_CACHE[key]

    if all(
        np.linalg.norm(angles - old) > 0.1
        for old in cache
    ):
        cache.insert(0, angles.copy())

    del cache[8:]


#Normalize a quaternion before using it in rotation math.
def _quat_normalize(quat):
    q = np.asarray(quat, dtype=float)
    return q / max(np.linalg.norm(q), 1e-12)


#Combine two quaternion rotations.
def _quat_multiply(a, b):
    ax, ay, az, aw = _quat_normalize(a)
    bx, by, bz, bw = _quat_normalize(b)
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=float)


#Convert orientation error into a three-axis rotation vector.
def _rotation_vector(target_quat, current_quat):
    target = _quat_normalize(target_quat)
    current = _quat_normalize(current_quat)
    error_quat = _quat_multiply(
        target, [-current[0], -current[1], -current[2], current[3]]
    )
    if error_quat[3] < 0:
        error_quat = -error_quat
    vector = error_quat[:3]
    length = np.linalg.norm(vector)
    if length < 1e-10:
        return 2.0 * vector
    angle = 2.0 * np.arctan2(length, error_quat[3])
    return angle * vector / length


#Compute forward kinematics on the planning robot.
def _fk_at(robot_body, q, client_id):
    for joint in range(JOINT_COUNT):
        p.resetJointState(
            robot_body, joint, float(q[joint]), physicsClientId=client_id
        )
    state = p.getLinkState(
        robot_body, END_LINK, computeForwardKinematics=True,
        physicsClientId=client_id
    )
    return np.asarray(state[4], dtype=float), np.asarray(state[5], dtype=float)


#Build the Jacobian from joint axes and wrist position.
def _get_jacobian_geometric(robot_body, q, client_id):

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

        axis = np.asarray(p.rotateVector(poses[i][5], axes[i]), dtype=float)
        axis /= max(np.linalg.norm(axis), 1e-12)
        j[:3, i] = np.cross(axis, end - origin)
        j[3:, i] = axis
    return end, orientation, j


#Estimate the Jacobian with small joint angle changes.
def _get_jacobian_numeric(robot_body, q, client_id):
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


#Use the calibrated Jacobian calculation for this robot.
def _get_custom_jacobian(robot_body, q, client_id):
    if IK_USE_NUMERIC_JACOBIAN.get((client_id, robot_body), False):
        return _get_jacobian_numeric(robot_body, q, client_id)
    return _get_jacobian_geometric(robot_body, q, client_id)


#Find the Cartesian position and orientation errors.
def _pose_residual(position, orientation, goal_position, goal_orientation):
    linear = np.asarray(goal_position, dtype=float) - np.asarray(position)
    angular = _rotation_vector(goal_orientation, orientation)
    return linear, angular


#Solve dq = J.T @ (J @ J.T + damping squared times I)^-1 @ error.
def _dls_joint_update(jacobian, linear_error, angular_error,
                      reference_offset=None, gain=1.0, max_step=IK_MAX_STEP_RAD):
    weight = np.diag([1.0, 1.0, 1.0,
                      IK_ORIENTATION_WEIGHT, IK_ORIENTATION_WEIGHT,
                      IK_ORIENTATION_WEIGHT])
    weighted_j = weight @ jacobian
    error = weight @ np.concatenate([linear_error, angular_error])
    lam = IK_DAMPING
    matrix = weighted_j @ weighted_j.T + lam * lam * np.eye(6)
    update = weighted_j.T @ np.linalg.solve(matrix, error)
    if reference_offset is not None:

        update += IK_SECONDARY_GAIN * reference_offset
    update *= gain
    largest = np.max(np.abs(update))
    if largest > max_step:
        update *= max_step / largest
    return update


#Combine position and rotation errors for IK comparisons.
def _pose_metric(linear, angular):
    return float(np.linalg.norm(linear) + 0.25 * np.linalg.norm(angular))


#Iterate the damped least-squares update from one joint guess.
def _solve_ik_seed(ghost, seed, lower, upper, position, orientation,
                   reference, quick):
    q = np.clip(np.asarray(seed, dtype=float), lower, upper)
    max_iter = IK_QUICK_ITERATIONS if quick else IK_MAX_ITERATIONS
    best_q = q.copy()
    best_cost = float('inf')
    best_pos = float('inf')
    best_ori = float('inf')
    stall = 0
    previous_cost = float('inf')

    for iteration in range(max_iter):
        #Allow the other robot to continue picking during long IK searches.
        busy_with_pickup = (ghost == IK_COPY.get(
            robot_a if ACTIVE_PICKUP_BELT == "A" else robot_b))
        if ACTIVE_PICKUP is not None and not busy_with_pickup and iteration % 8 == 0:
            step()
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


    _fk_at(ghost, best_q, ik_client)
    return best_q, best_pos, best_ori


#Try several starting joint positions without using the PyBullet IK solver.
def calculate_ik(robot, position, orientation, reference=None, quick=False):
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


#Compare geometric and numeric Jacobians at startup.
def calibrate_our_jacobians():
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


calibrate_our_jacobians()


#Convert a desired tool tip position into a wrist target.
def wrist_for_tcp(tcp_world, orientation, tcp):

    offset = p.rotateVector(
        orientation,
        list(tcp)
    )

    return np.array(tcp_world) - np.array(offset)


#Store the grasped object's pose relative to the wrist.
def relative_cube_pose(robot, cube):

    wp, wq = get_wrist_pose(robot)
    cp, cq = get_cube_pose(cube)

    inv_p, inv_q = p.invertTransform(wp, wq)

    return p.multiplyTransforms(
        inv_p, inv_q, cp, cq
    )


#Convert an object target pose into a wrist pose.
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


#Find how far the oriented object extends downward.
def object_vertical_half_extent(object_type, orientation):
    matrix = np.array(p.getMatrixFromQuaternion(orientation)).reshape(3, 3)
    if object_type == "cube":
        return float(CUBE_SIZE / 2 * np.sum(np.abs(matrix[2, :])))
    if object_type == "cylinder":
        axis_z = abs(float(matrix[2, 2]))
        return (CYLINDER_HEIGHT / 2 * axis_z +
                CYLINDER_RADIUS * math.sqrt(max(0.0, 1 - axis_z * axis_z)))
    raise ValueError(f"Unknown object shape: {object_type}")


#Estimate the object radius needed for clearance checks.
def object_horizontal_radius(object_type):
    if object_type == "cube":

        return CUBE_SIZE / 2
    if object_type == "cylinder":
        return math.hypot(CYLINDER_RADIUS, CYLINDER_HEIGHT / 2)
    raise ValueError(f"Unknown object shape: {object_type}")


#Check that a box or cylinder is resting in an upright pose.
def object_is_upright(object_type, orientation, tolerance=0.16):
    matrix = np.array(p.getMatrixFromQuaternion(orientation)).reshape(3, 3)
    if object_type == "cylinder":
        return abs(float(matrix[2, 2])) >= math.cos(tolerance)
    return max(abs(float(x)) for x in matrix[2, :]) >= math.cos(tolerance)


#List allowed upright orientations for each shape.
def placement_orientations(object_type):
    if object_type == "cube":

        return PLACE_ORIENTATIONS

    return [p.getQuaternionFromEuler([roll, 0, yaw])
            for roll in (0, math.pi)
            for yaw in (0, math.pi / 2, math.pi, 3 * math.pi / 2)]


#Predict a held object's pose from the planning robot.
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


#Check that a carried object clears both conveyors.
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


#Check robot joint limits and collisions at one pose.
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


#Check clearance along a full joint-space segment.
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


#Check the two arm models for nearby contact points.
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


#Check the relative clearance during simultaneous motion.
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


#Send joint targets to PyBullet's position controllers.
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


#Keep joint motion within the requested speed limit.
def required_duration(start, target, requested):

    max_change = np.max(
        np.abs(target - start)
    )

    minimum = (
        1.875 * max_change / MAX_VELOCITY
    )

    return max(requested, minimum)


#Wait until the motors finish following their joint targets.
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


#Move one arm on a smooth joint-space trajectory.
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


#Move both arms together while checking their joint paths.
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


#Solve the wrist pose and move the arm to its joint target.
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


#Move the tool tip to a requested world position.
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


#Create one cube or cylinder with collision geometry.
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

    for robot_or_tool in (robot_a, robot_b, gripper_a, suction_b):
        for link in range(-1, p.getNumJoints(robot_or_tool)):
            p.setCollisionFilterPair(robot_or_tool, body, link, -1, 0)
    return body


PICKUP = np.array([
    BELT_CENTER[0] + BELT_RADIUS_X,
    BELT_CENTER[1],
    CUBE_Z
])


#Use one custom IK update per simulation frame for moving targets.
def command_custom_wrist(robot, target_position, target_orientation, gain=0.55):
    current = get_joints(robot)
    lower, upper = get_limits(robot)
    wrist_position, wrist_orientation, jacobian = _get_custom_jacobian(
        IK_COPY[robot], current, ik_client
    )
    linear, angular = _pose_residual(
        wrist_position, wrist_orientation, target_position, target_orientation
    )
    update = _dls_joint_update(
        jacobian, linear, angular, gain=gain,
        max_step=MAX_PICKUP_JOINT_CHANGE_PER_STEP
    )
    target = np.clip(current + update, lower, upper)
    if not np.all(np.isfinite(target)):
        raise RuntimeError(f"Robot {robot_name(robot)} custom IK produced invalid joints")
    command_joints(robot, target)


#Track a moving target with Robot A's finger gripper.
def command_precision_tcp(target_tcp):
    wrist = wrist_for_tcp(target_tcp, DOWN, GRIPPER_TCP)
    command_custom_wrist(robot_a, wrist, DOWN)


#Find a reachable shared pose for the forward handoff.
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


        orientations = HANDOFF_ORIENTATIONS[2:] + [
            p.getQuaternionFromEuler([math.pi, math.pi / 2, 0]),
            p.getQuaternionFromEuler([math.pi, -math.pi / 2, 0]),
        ]
    else:
        orientations = HANDOFF_ORIENTATIONS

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


#List candidate release points near a belt's inner edge.
def placement_positions(belt="B"):

    offsets = [-0.065, 0.065, 0.0, -0.10, 0.10,
               -0.15, 0.15, -0.21, 0.21, -0.27, 0.27]
    preferred = PREFERRED_PLACE.copy()
    preferred[0] *= -1 if belt == "A" else 1
    center = belt_center(belt)
    phase = 0.0 if belt == "A" else math.pi
    return [preferred] + [
        ellipse_path(center, phase + offset)
        for offset in offsets[1:]
    ]


#Provide raised waypoints when a direct move is blocked.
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


#Test one release pose and its collision-checked approach.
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
    receiver_robot=robot_b,
    belt="B",
):


    if not moving_slot_entry(belt, position)[2]:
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
            receiver_robot,
            above_wp,
            above_wq,
            reference=current_joints,
            quick=quick
        )

        place_joints = calculate_ik(
            receiver_robot,
            place_wp,
            place_wq,
            reference=above_joints,
            quick=quick
        )

    except RuntimeError:
        rejection_counts["IK failure"] += 1
        return None

    final_ok, reason, _ = configuration_valid(
        receiver_robot,
        place_joints,
        relative_b=relative_b,
        allow_table_b_contact=(belt == "B"),
        allow_table_a_contact=(belt == "A"),
        object_type=object_type,
    )

    if not final_ok:
        rejection_counts["destination: " + reason] += 1
        return None

    lowering_ok, reason, _ = validate_joint_path(
        receiver_robot,
        above_joints,
        place_joints,
        relative_b=relative_b,
        allow_final_contact=(belt == "B"),
        allow_table_a_contact=(belt == "A"),
        object_type=object_type,
    )

    if not lowering_ok:
        rejection_counts["lowering: " + reason] += 1
        return None

    transport_ok, reason, _ = validate_joint_path(
        receiver_robot,
        current_joints,
        above_joints,
        relative_b=relative_b,
        object_type=object_type,
    )

    if transport_ok:

        return {
            "belt": belt,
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
                receiver_robot,
                wp,
                wq,
                reference=current_joints,
                quick=True,
            )

        except RuntimeError:
            continue

        first_ok, _, _ = validate_joint_path(
            receiver_robot,
            current_joints,
            waypoint_joints,
            relative_b=relative_b,
            object_type=object_type,
        )

        if not first_ok:
            continue

        second_ok, _, _ = validate_joint_path(
            receiver_robot,
            waypoint_joints,
            above_joints,
            relative_b=relative_b,
            object_type=object_type,
        )

        if not second_ok:
            continue

        return {
            "belt": belt,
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


#Search for a safe placement path using our custom IK.
def find_place(relative_b, cube, object_type="cube",
               receiver_robot=robot_b, belt="B"):

    print(f"Searching for Conveyor {belt} placement (fast progressive mode)...")

    start_time = time.perf_counter()

    current_joints = get_joints(receiver_robot)
    current_cube_pos, current_cube_ori = get_cube_pose(cube)

    current_cube_pos = np.array(current_cube_pos)

    positions = placement_positions(belt)
    orientations = placement_orientations(object_type)
    if object_type == "cylinder" and receiver_robot == robot_b:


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

    #The first cylinder on B benefited from full IK at the inner edge.
    if belt == "B" and object_type == "cylinder" and not (
            (belt, object_type) in PLACEMENT_HINTS):
        checked += 1
        result = try_placement(
            positions[0], orientations[0], 0.12, relative_b,
            current_joints, current_cube_pos, current_cube_ori,
            rejection_counts, object_type=object_type, quick=False,
            receiver_robot=receiver_robot, belt=belt,
        )
        if result is not None:
            PLACEMENT_HINTS[(belt, object_type)] = {
                "position": result["position"].copy(),
                "orientation": result["orientation"],
                "height": result["height"],
            }
            print("[PLACEMENT] Found cylinder placement with full IK", flush=True)
            return result

    if (belt, object_type) in PLACEMENT_HINTS:
        hint = PLACEMENT_HINTS[(belt, object_type)]
        for quick_mode in (True, False):
            checked += 1
            result = try_placement(
                hint["position"], hint["orientation"], hint["height"],
                relative_b, current_joints, current_cube_pos, current_cube_ori,
                rejection_counts, object_type=object_type, quick=quick_mode,
                receiver_robot=receiver_robot, belt=belt,
            )
            if result is not None:
                print("REVALIDATED SHAPE PLACEMENT HINT "
                      f"({'quick' if quick_mode else 'multi-seed'})", flush=True)
                return result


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
                quick=True,
                receiver_robot=receiver_robot, belt=belt,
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

                PLACEMENT_HINTS[(belt, object_type)] = {
                    "position": result["position"].copy(),
                    "orientation": result["orientation"],
                    "height": result["height"],
                }
                return result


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
                    quick=False,
                    receiver_robot=receiver_robot, belt=belt,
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

                    PLACEMENT_HINTS[(belt, object_type)] = {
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


#Move the loaded arm clear of the handoff before crossing the conveyor
def retreat_carrier(robot, cube, relative):
    position, orientation = get_cube_pose(cube)
    position = np.asarray(position, dtype=float)
    sign = -1 if robot == robot_a else 1
    offsets = [
        [sign * 0.05, 0, 0], [sign * 0.10, 0, 0],
        [sign * 0.05, 0, 0.05], [0, 0, 0.05],
        [0, -0.05, 0], [0, 0.05, 0],
    ]
    for quick in ((False,) if robot == robot_b else (True, False)):
        for offset in offsets:
            wrist, wrist_ori = wrist_for_cube_pose(
                position + np.asarray(offset), orientation, *relative
            )
            try:
                joints = calculate_ik(robot, wrist, wrist_ori, quick=quick)
                #Retain the proven forward retreat when Robot B carries.
                if robot == robot_a:
                    valid, _, _ = validate_joint_path(
                        robot, get_joints(robot), joints,
                        relative_b=relative,
                    )
                    if not valid:
                        continue
                move_joints(robot, joints)
                print(
                    f"Robot {robot_name(robot)} retreat offset: {offset}",
                    flush=True
                )
                return
            except RuntimeError:
                continue
    raise RuntimeError(f"Robot {robot_name(robot)} cannot retreat safely")


home_a = get_joints(robot_a)
home_b = get_joints(robot_b)


FOLLOW_RETRACT_SECONDS = 0.18


PLACEMENT_HIGH_HOVER = 0.24
PLACEMENT_MIN_HOVER = 0.16
PLACEMENT_GATE_WINDOW_X = 0.145
PLACEMENT_GATE_WINDOW_Y = 0.44
PLACEMENT_DESCENT_SECONDS = 0.50

PLACEMENT_MIN_HOLD_SECONDS = 0.42
PLACEMENT_SLOT_CLEARANCE = 0.38
PLACEMENT_RELEASE_SPACING = 0.25
PLACEMENT_SETTLE_ESTIMATE = 0.26
PLACEMENT_MAX_RETRIES = 2
PLACEMENT_GAP_SAMPLE = 0.025
PLACEMENT_ARRIVAL_MARGIN = 0.30
PLACEMENT_STABILIZE_SECONDS = 0.12
PLACEMENT_SHORT_FOLLOW_SECONDS = 0.08
PLACEMENT_MAX_CORRECTION_SECONDS = 0.20
PICKUP_HOVER_HEIGHT = 0.14
PICKUP_APPROACH_Y = 0.40
PICKUP_DESCENT_FINISH_Y = 0.035
PICKUP_MAX_WAIT_LAPS = 4
DIRECTIONAL_COUNTS = defaultdict(int)


#Return the objects currently circulating on a belt.
def loads_on_belt(belt):
    if belt == "A":
        return [dict(body=body, **info) for body, info in SOURCE_LOADS.items()]
    return list(DESTINATION_LOADS)


#Return the center coordinates for the selected belt.
def belt_center(belt):
    return BELT_CENTER if belt == "A" else BELT_B_CENTER


#Locate the pickup point closest to the two robots.
def inner_pickup(belt):

    return np.array([
        belt_center(belt)[0] + (BELT_RADIUS_X if belt == "A" else -BELT_RADIUS_X),
        0.0, CUBE_Z,
    ])


#Stop conveyor motion once a robot has grasped an object.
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


#Predict the closest belt load at a requested time.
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


#Register a released object so it keeps following the correct moving belt
def register_load(belt, body, object_type, planned_upright=None, release_pose=None):
    position, measured_orientation = (
        release_pose if release_pose is not None
        else p.getBasePositionAndOrientation(body)
    )
    center = belt_center(belt)
    dx = (position[0] - center[0]) / BELT_RADIUS_X
    dy = (position[1] - center[1]) / BELT_RADIUS_Y
    phase = math.atan2(dy, dx)
    track = ellipse_path(center, phase)
    alignment = float(np.linalg.norm(np.asarray(position) - track))
    if alignment > MAX_DESTINATION_SNAP:
        raise RuntimeError(
            f"{object_type} release misaligned with Conveyor {belt}: "
            f"{alignment:.4f} m (max {MAX_DESTINATION_SNAP:.3f})"
        )
    spacing = belt_spacing(belt, track)
    if spacing < OBJECT_SEPARATION:
        raise RuntimeError(
            f"Conveyor {belt} release overlaps another object ({spacing:.3f} m)"
        )
    upright = (list(planned_upright) if planned_upright is not None
               else measured_orientation)
    if not object_is_upright(object_type, upright):
        raise RuntimeError(f"Planned {object_type} orientation is not upright")

    for old in loads_on_belt(belt):
        p.setCollisionFilterPair(body, old["body"], -1, -1, 0)

    p.resetBasePositionAndOrientation(body, track.tolist(), upright)
    p.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0])
    record = {
        "body": body,
        "type": object_type,
        "phase_offset": phase - BELT_ANGULAR_SPEED * elapsed,
        "orientation": upright,
    }
    if belt == "A":
        SOURCE_LOADS[body] = {key: value for key, value in record.items()
                              if key != "body"}
    else:
        DESTINATION_LOADS.append(record)
    print(
        f"[BELT {belt}] PLACED {object_type} #{body}: "
        f"{len(loads_on_belt(belt))}/{MAX_OBJECTS} loads, "
        f"track error {alignment * 1000:.1f} mm, "
        f"spacing {spacing:.3f} m, upright=YES", flush=True
    )


#Use custom Jacobian tracking to correct tool tip position
def command_realtime_tcp(robot, tcp, orientation, tcp_offset):
    wrist = wrist_for_tcp(tcp, orientation, tcp_offset)
    command_custom_wrist(robot, wrist, orientation)


#Compute the true tool tip position from the wrist pose.
def actual_tcp(robot, local_tcp):
    wp, wq = get_wrist_pose(robot)
    return np.asarray(wp) + np.asarray(p.rotateVector(wq, local_tcp.tolist()))


#Move a robot over many frames without blocking the other arm.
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


#Keep picking up the next shape while the other arm is placing
def pickup_generator(belt):
    robot = robot_a if belt == "A" else robot_b
    tool = GRIPPER_TCP if belt == "A" else SUCTION_TCP
    standby = inner_pickup(belt) + [0, 0, PICKUP_HOVER_HEIGHT]
    home = home_a if belt == "A" else home_b
    direction = 1 if belt == "A" else -1


    print(f"[ASYNC] Robot {robot_name(robot)} returning for next object", flush=True)
    yield from generator_joint_move(robot, home, MOVE_TIME)
    print(f"[ASYNC] Robot {robot_name(robot)} moving into HIGH pickup standby", flush=True)
    standby_wrist = wrist_for_tcp(standby, DOWN, tool)
    standby_joints = calculate_ik(robot, standby_wrist, DOWN)
    yield from generator_joint_move(robot, standby_joints, MOVE_TIME)
    planned_error = float(np.linalg.norm(actual_tcp(robot, tool) - standby))
    print(f"[ASYNC] Robot {robot_name(robot)} planned standby error: "
          f"{planned_error:.4f} m", flush=True)
    steady_frames = 0
    for _ in range(round(PREPOSITION_TIME / DT)):
        command_realtime_tcp(robot, standby, DOWN, tool)
        hover_now = float(np.linalg.norm(actual_tcp(robot, tool) - standby))
        steady_frames = steady_frames + 1 if hover_now < 0.012 else 0
        yield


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


                remaining = -direction * pos[1]
                prev = prior.get(body)
                approaching = (prev is not None and
                               direction * (pos[1] - prev[1]) > 1e-6)
                if (approaching and 0.02 <= remaining <= PICKUP_APPROACH_Y and
                        abs(pos[0] - inner_pickup(belt)[0]) <= TRACK_WINDOW_X):
                    choices.append((remaining, body, load["type"]))
            if choices:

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

                    selected = None
                    interaction = None
        command_realtime_tcp(robot, target, DOWN, tool)
        prior = positions
        yield

    raise RuntimeError(f"Robot {robot_name(robot)} could not intercept an object "
                       f"on Conveyor {belt} within {PICKUP_MAX_WAIT_LAPS} laps")


#Start a background pickup on the chosen conveyor
def spawn_pickup(belt):
    global ACTIVE_PICKUP, ACTIVE_PICKUP_BELT, READY_PICKUP, PICKUP_FAILURE
    if ACTIVE_PICKUP is not None or READY_PICKUP is not None:
        raise RuntimeError("Background pickup already pending")
    PICKUP_FAILURE = None
    ACTIVE_PICKUP = pickup_generator(belt)
    ACTIVE_PICKUP_BELT = belt


#Wait for a background pickup while physics keeps running.
def receive_pickup(belt):
    global READY_PICKUP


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


#Hand the load from Robot A's fingers to Robot B's suction tool
def perform_handoff_a_to_b(body, object_type, interaction):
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


#Use the same safe constraint swap as the A-to-B grasp helper
def transfer_grasp(interaction, donor, receiver):
    if interaction.object_owner != donor:
        raise RuntimeError("Handoff attempted by a robot without the object")
    if interaction.get_distance(receiver) > interaction.grasp_tolerance:
        raise RuntimeError("Receiving gripper is too far from the object")
    previous = interaction.grasp_constraint
    interaction.grasp_constraint = None
    interaction.object_owner = None
    try:
        attached = interaction.attach_object(receiver)
    except Exception:
        interaction.grasp_constraint = previous
        interaction.object_owner = donor
        raise
    if not attached:
        interaction.grasp_constraint = previous
        interaction.object_owner = donor
        raise RuntimeError("Receiving robot could not attach the object")
    p.removeConstraint(previous)
    print(f"[HANDOFF] Robot {robot_name(donor)} -> Robot "
          f"{robot_name(receiver)} ownership transferred", flush=True)


#Find a shared pose that lets Robot B hold the load while Robot A approaches.
def find_reverse_handoff(relative_b, body, object_type):
    print("Searching for reverse B -> A handoff...", flush=True)
    current_a = get_joints(robot_a)
    current_b = get_joints(robot_b)
    base_orientation = np.asarray(get_cube_pose(body)[1])
    positions = [
        np.array([x, y, z], dtype=float)
        for x, y, z in (
            (0.00, 0.20, 0.75), (-0.10, 0.20, 0.75),
            (0.10, 0.20, 0.75), (0.00, 0.00, 0.75),
            (-0.20, 0.20, 0.75), (0.00, 0.20, 0.80),
            (0.10, 0.00, 0.75), (-0.10, 0.00, 0.75),
            (0.00, -0.15, 0.75), (-0.10, 0.20, 0.68),
        )
    ]
    #Prefer an overhead grasp so Robot A can lower upright objects later.
    receive_modes = [
        (DOWN, np.array([-0.085, 0, 0]), np.array([-0.15, 0, 0])),
        (DOWN, np.array([0, -0.085, 0]), np.array([0, -0.15, 0])),
        (p.getQuaternionFromEuler([0, math.pi / 2, 0]),
         np.array([-0.015, 0, 0]), np.array([-0.12, 0, 0])),
        (p.getQuaternionFromEuler([-math.pi / 2, 0, 0]),
         np.array([0, -0.015, 0]), np.array([0, -0.12, 0])),
    ]
    object_orientations = [base_orientation]
    for yaw in (math.pi / 2, math.pi, -math.pi / 2):
        rotation = p.getQuaternionFromEuler([0, 0, yaw])
        object_orientations.append(_quat_multiply(rotation, base_orientation))

    for quick in (True, False):
        for position in positions:
            for orientation in object_orientations:
                if not object_is_upright(object_type, orientation):
                    continue
                wrist_b, ori_b = wrist_for_cube_pose(
                    position, orientation, *relative_b
                )
                try:
                    qb = calculate_ik(
                        robot_b, wrist_b, ori_b,
                        reference=current_b, quick=quick
                    )
                except RuntimeError:
                    continue
                #Reject the carrier path before solving the receiving arm.
                if not validate_joint_path(
                    robot_b, current_b, qb, relative_b=relative_b,
                    object_type=object_type
                )[0]:
                    continue
                for receive_ori, contact_delta, approach_delta in receive_modes:
                    pre_wrist = wrist_for_tcp(
                        position + approach_delta, receive_ori, GRIPPER_TCP
                    )
                    close_wrist = wrist_for_tcp(
                        position + contact_delta, receive_ori, GRIPPER_TCP
                    )
                    try:
                        qa = calculate_ik(
                            robot_a, pre_wrist, receive_ori,
                            reference=current_a, quick=quick
                        )
                        close = calculate_ik(
                            robot_a, close_wrist, receive_ori,
                            reference=qa, quick=quick
                        )
                    except RuntimeError:
                        continue
                    if not validate_coordinated_path(
                            current_a, qa, current_b, qb):
                        continue
                    if not validate_joint_path(robot_a, qa, close)[0]:
                        continue
                    if any(
                        not robots_separated(
                            qa + quintic(fraction) * (close - qa), qb
                        ) for fraction in np.linspace(0, 1, 12)
                    ):
                        continue
                    print(
                        f"Selected reverse handoff: {np.round(position, 4)}",
                        flush=True
                    )
                    return {
                        "object_position": position,
                        "object_orientation": orientation,
                        "robot_a_pre": qa,
                        "robot_b_hold": qb,
                        "robot_a_contact": close,
                        "receive_orientation": receive_ori,
                        "contact_delta": contact_delta,
                    }
    raise RuntimeError("No collision-checked B -> A handoff pose found")


#Bring both robots together and pass the carried object from B to A.
def perform_handoff_b_to_a(body, object_type, interaction):
    if interaction.object_owner != robot_b:
        raise RuntimeError("Robot B must own the object before reverse handoff")
    relative_b = relative_cube_pose(robot_b, body)
    plan = timed("B->A handoff IK", find_reverse_handoff,
                 relative_b, body, object_type)
    timed("B->A coordinated motion", move_both,
          plan["robot_a_pre"], plan["robot_b_hold"])
    position, _ = get_cube_pose(body)
    orientation = plan["receive_orientation"]
    contact = np.asarray(position) + plan["contact_delta"]
    wrist = wrist_for_tcp(contact, orientation, GRIPPER_TCP)
    #Re-solve once using the actual object pose after the coordinated move.
    close = calculate_ik(
        robot_a, wrist, orientation,
        reference=plan["robot_a_contact"], quick=False
    )
    if not robots_separated(close, get_joints(robot_b)):
        raise RuntimeError("Reverse handoff close pose violates arm clearance")
    move_joints(robot_a, close, duration=0.55)
    distance = interaction.get_distance(robot_a)
    #Use small custom IK corrections only when the new grasp is marginal.
    if distance > interaction.grasp_tolerance - 0.012:
        for _ in range(round(0.35 / DT)):
            position, _ = get_cube_pose(body)
            contact = np.asarray(position) + plan["contact_delta"]
            wrist = wrist_for_tcp(contact, orientation, GRIPPER_TCP)
            command_custom_wrist(robot_a, wrist, orientation, gain=0.65)
            step()
            distance = interaction.get_distance(robot_a)
            if distance < interaction.grasp_tolerance - 0.015:
                break
    if not robots_separated(get_joints(robot_a), get_joints(robot_b)):
        raise RuntimeError("Reverse handoff arms are too close")
    print(f"[HANDOFF] Robot A grasp distance: {distance:.3f} m", flush=True)
    transfer_grasp(interaction, robot_b, robot_a)
    return relative_cube_pose(robot_a, body)


#Track the carried object's desired pose during a move
def command_follow_object(robot, body, relative, ideal_position, ideal_orientation):
    wrist, orientation = wrist_for_cube_pose(
        ideal_position, ideal_orientation, *relative
    )
    command_custom_wrist(robot, wrist, orientation, gain=0.70)


#Choose a collision-checked hover pose above the release point
def plan_high_placement_hold(receiver, placement, relative, object_type):
    belt = placement["belt"]
    start = get_joints(receiver)
    final = np.asarray(placement["path"][-1])
    position = np.asarray(placement["position"], dtype=float)
    orientation = placement["orientation"]
    prefix = [np.asarray(q) for q in placement["path"][:-1]]

    for height in (PLACEMENT_HIGH_HOVER, 0.21, 0.18, PLACEMENT_MIN_HOVER):
        if height <= placement.get("height", 0.12) + 0.001:
            continue
        wrist, wrist_ori = wrist_for_cube_pose(
            position + [0, 0, height], orientation, *relative
        )
        try:
            hover = calculate_ik(
                receiver, wrist, wrist_ori,
                reference=prefix[-1] if prefix else final, quick=True
            )
        except RuntimeError:
            continue
        good, _, _ = configuration_valid(
            receiver, hover, relative_b=relative, object_type=object_type
        )
        if not good:
            continue
        good, _, _ = validate_joint_path(
            receiver, hover, final, relative_b=relative,
            allow_final_contact=(belt == "B"),
            allow_table_a_contact=(belt == "A"), object_type=object_type
        )
        if not good:
            continue
        good, _, _ = validate_joint_path(
            receiver, start, hover, relative_b=relative,
            object_type=object_type
        )
        if good:
            return [hover], height
        if prefix:
            chain = prefix + [hover]
            first, _, _ = validate_joint_path(
                receiver, start, chain[0], relative_b=relative,
                object_type=object_type
            )
            remaining = all(
                validate_joint_path(
                    receiver, chain[i - 1], chain[i],
                    relative_b=relative, object_type=object_type
                )[0] for i in range(1, len(chain))
            )
            if first and remaining:
                return chain, height
    raise RuntimeError(
        f"Robot {robot_name(receiver)} has no validated high placement pose"
    )


#Move the receiving arm through one placement waypoint.
def move_placement_segment(receiver, target, duration=MOVE_TIME):
    move_joints(receiver, target, duration)


#Predict where the belt slot enters the lowering area.
def moving_slot_entry(belt, fixed_release_position):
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


#Find a release window with enough clearance from the other moving loads.
def _timed_placement_gap(belt, placement_point, descend_seconds):
    if not loads_on_belt(belt):
        return PLACEMENT_MIN_HOLD_SECONDS, float("inf")
    point = np.asarray(placement_point, dtype=float)
    lap = 2.0 * math.pi / BELT_ANGULAR_SPEED
    for threshold in (PLACEMENT_SLOT_CLEARANCE, 0.33):
        tests = int(math.ceil(lap / PLACEMENT_GAP_SAMPLE)) + 2
        for k in range(tests):
            wait = PLACEMENT_MIN_HOLD_SECONDS + k * PLACEMENT_GAP_SAMPLE
            arrival = wait + descend_seconds
            gaps = [
                belt_spacing(belt, point, seconds_ahead=arrival + delta)
                for delta in (-PLACEMENT_ARRIVAL_MARGIN, 0.0,
                              PLACEMENT_ARRIVAL_MARGIN)
            ]
            nearest = min(gaps)
            if nearest >= threshold:
                return wait, nearest
    raise RuntimeError(f"No safe Conveyor {belt} placement gap predicted")


#Hold the loaded robot high until the planned release slot is clear.
def wait_high_for_belt_gap(robot, body, placement, final_joints, hover_height):
    belt = placement["belt"]
    high = get_joints(robot).copy()
    clearance = float(get_cube_pose(body)[0][2]) - CUBE_Z
    if clearance < PLACEMENT_MIN_HOVER - 0.03:
        raise RuntimeError(f"Placement hold too low ({clearance:.3f} m)")
    duration = required_duration(
        high, np.asarray(final_joints), PLACEMENT_DESCENT_SECONDS
    )
    release_estimate = (
        duration + PLACEMENT_SETTLE_ESTIMATE +
        PLACEMENT_STABILIZE_SECONDS + PLACEMENT_SHORT_FOLLOW_SECONDS
    )
    hold, gap = _timed_placement_gap(belt, placement["position"], release_estimate)
    print(
        f"[BELT {belt}] HOLD HIGH {clearance:.3f} m; "
        f"safe gap in {hold:.2f}s; predicted clearance {gap:.3f} m",
        flush=True
    )
    end = elapsed + hold
    while elapsed < end - 0.5 * DT:
        command_joints(robot, high)
        step()
    return hold


#Check the actual object pose before removing the grasp constraint.
def _release_geometry(belt, body, kind):
    pos, ori = get_cube_pose(body)
    pos = np.asarray(pos, dtype=float)
    center = belt_center(belt)
    phase = math.atan2((pos[1] - center[1]) / BELT_RADIUS_Y,
                       (pos[0] - center[0]) / BELT_RADIUS_X)
    track = ellipse_path(center, phase)
    error = float(np.linalg.norm(pos - track))
    gap = belt_spacing(belt, track)
    upright = object_is_upright(kind, ori, tolerance=0.27)
    return pos, ori, phase, track, error, gap, upright


def release_at_reachable_point(belt, body, kind, interaction, relative, placement):
    receiver = robot_b if belt == "B" else robot_a
    position = np.asarray(placement["position"], dtype=float)
    orientation = placement["orientation"]
    if interaction.object_owner != receiver:
        raise RuntimeError(f"Robot {robot_name(receiver)} lost object before placement")

    for _ in range(max(1, round(PLACEMENT_STABILIZE_SECONDS / DT))):
        command_follow_object(receiver, body, relative, position, orientation)
        step()

    center = belt_center(belt)
    release_phase = math.atan2((position[1] - center[1]) / BELT_RADIUS_Y,
                               (position[0] - center[0]) / BELT_RADIUS_X)
    start = elapsed
    frames = max(1, round(PLACEMENT_SHORT_FOLLOW_SECONDS / DT))
    for _ in range(frames):
        delta = min(PLACEMENT_SHORT_FOLLOW_SECONDS, elapsed - start + DT)
        ideal = ellipse_path(center, release_phase + BELT_ANGULAR_SPEED * delta)
        command_follow_object(receiver, body, relative, ideal, orientation)
        step()

    #Only release when alignment, orientation, and spacing all pass.
    total = max(1, round(PLACEMENT_MAX_CORRECTION_SECONDS / DT))
    for correction in range(total + 1):
        pos, ori, phase, track, error, gap, upright = _release_geometry(
            belt, body, kind
        )
        rotation_ok = orientation_error(ori, orientation) <= 0.48
        if (error <= MAX_DESTINATION_SNAP and
                gap >= PLACEMENT_RELEASE_SPACING and
                upright and rotation_ok):
            captured_pose = (tuple(pos), tuple(ori))
            if not interaction.release_object(receiver):
                raise RuntimeError("Could not detach placed object")
            if interaction.object_owner is not None:
                raise RuntimeError("Object ownership did not clear")
            register_load(belt, body, kind, planned_upright=orientation,
                          release_pose=captured_pose)
            print(
                f"[BELT {belt}] RELEASED {kind} #{body}; "
                f"alignment {error * 1000:.1f} mm, spacing {gap:.3f} m",
                flush=True
            )
            #Retract along the moving belt to avoid dragging the object.
            retreat_frames = max(1, round(FOLLOW_RETRACT_SECONDS / DT))
            for tick in range(retreat_frames):
                t = (tick + 1) * DT
                next_phase = phase + BELT_ANGULAR_SPEED * t
                retreat_pose = ellipse_path(center, next_phase)
                retreat_pose[2] += 0.14 * quintic(t / FOLLOW_RETRACT_SECONDS)
                command_follow_object(receiver, body, relative,
                                      retreat_pose, orientation)
                step()
            return True
        if correction < total:
            command_follow_object(receiver, body, relative, position, orientation)
            step()

    print(
        f"[BELT {belt}] Placement held for recovery: "
        f"error={error:.3f} m, spacing={gap:.3f} m, upright={upright}",
        flush=True
    )
    return False


#Plan and execute a checked release on either of the two conveyors.
def place_received_object(source_belt, body, object_type, interaction, relative):
    belt = "B" if source_belt == "A" else "A"
    receiver = robot_b if belt == "B" else robot_a
    if interaction.object_owner != receiver:
        raise RuntimeError(f"Robot {robot_name(receiver)} must own the load")
    #Skip an unnecessary stationary delay before placement.
    retreat_carrier(receiver, body, relative)
    placement = timed(f"{belt} placement IK", find_place,
                      relative, body, object_type, receiver, belt)
    approach, hover_height = plan_high_placement_hold(
        receiver, placement, relative, object_type
    )
    for waypoint in approach:
        move_placement_segment(receiver, waypoint)
    hover_joints = get_joints(receiver).copy()
    final = placement["path"][-1]

    for attempt in range(PLACEMENT_MAX_RETRIES):
        if attempt:
            print(f"[BELT {belt}] Re-timing placement gap", flush=True)
        wait_high_for_belt_gap(
            receiver, body, placement, final, hover_height
        )
        move_placement_segment(
            receiver, final, duration=PLACEMENT_DESCENT_SECONDS
        )
        if release_at_reachable_point(
                belt, body, object_type, interaction, relative, placement):
            break
        move_placement_segment(receiver, hover_joints)
        if interaction.object_owner != receiver:
            raise RuntimeError("Grasp lost during placement recovery")
    else:
        raise RuntimeError(
            f"Robot {robot_name(receiver)} could not safely place "
            f"{object_type} #{body}"
        )

    #The next handoff starts from the safe post-release configuration.
    #Avoid forcing a full home return between every pair of objects.
    DIRECTIONAL_COUNTS[source_belt] += 1
    print(f"[DONE] {object_type} #{body}: Conveyor {source_belt} -> "
          f"Conveyor {belt}", flush=True)


SPACING_MAX_PEAK_PHASE_ADJUST_RATE = 0.17
SPACING_MIN_CORRECTION_SECONDS = 3.0


#Calculate how much each belt load must shift to become even.
def calculate_uniform_phase_adjustments(loads):
    count = len(loads)
    if count < 2:
        return []
    period = 2.0 * math.pi
    ordered = sorted(
        ((float(load["phase_offset"]) % period, load) for load in loads),
        key=lambda pair: pair[0],
    )
    ideal_increment = period / count


    anchor = sum(
        phase - index * ideal_increment
        for index, (phase, _) in enumerate(ordered)
    ) / count
    return [
        (load, float(load["phase_offset"]),
         (anchor + index * ideal_increment) - phase)
        for index, (phase, load) in enumerate(ordered)
    ]


#Move the belt loads toward equal spacing after each full transfer.
def equalize_destination_spacing(belt="B"):
    loads = loads_on_belt(belt)
    count = len(loads)
    if count < 2:
        return
    #Keep references to the live dictionaries when updating belt phases.
    live = (list(SOURCE_LOADS.values()) if belt == "A" else DESTINATION_LOADS)
    adjustments = calculate_uniform_phase_adjustments(live)
    greatest = max(abs(delta) for _, _, delta in adjustments)
    if greatest < 1e-5:
        print(f"[SPACING] Conveyor {belt} already evenly spaced", flush=True)
        return
    duration = max(
        SPACING_MIN_CORRECTION_SECONDS,
        1.875 * greatest / SPACING_MAX_PEAK_PHASE_ADJUST_RATE,
    )
    frames = max(1, math.ceil(duration / DT))
    print(
        f"[SPACING] Evening {count} loads on Conveyor {belt}: "
        f"max correction {math.degrees(greatest):.1f} degrees over "
        f"{frames * DT:.1f} simulated seconds", flush=True
    )
    for frame in range(frames):
        fraction = quintic((frame + 1) / frames)
        for load, initial, shift in adjustments:
            load["phase_offset"] = initial + fraction * shift
        step()

    angles = sorted(float(load["phase_offset"]) % (2 * math.pi)
                    for load in live)
    gaps = [
        (angles[(i + 1) % count] - angles[i]) % (2 * math.pi)
        for i in range(count)
    ]
    expected = 2 * math.pi / count
    if max(abs(gap - expected) for gap in gaps) > 1e-6:
        raise RuntimeError(f"Conveyor {belt} spacing did not converge")
    print(
        f"[SPACING] PASS: Conveyor {belt} loads are "
        f"{360.0 / count:.1f} degrees apart", flush=True
    )


#Verify that every object is upright, on track, and clear of its neighbors
def verify_round(destination, expected):
    loads = loads_on_belt(destination)
    other = "B" if destination == "A" else "A"
    remaining = loads_on_belt(other)
    if len(loads) != expected or remaining:
        raise RuntimeError(
            f"Expected {expected} on {destination} and zero on {other}; "
            f"found {len(loads)} and {len(remaining)}"
        )
    center = belt_center(destination)
    positions = []
    for load in loads:
        body = load["body"]
        pos, ori = get_cube_pose(body)
        normalized = math.hypot(
            (pos[0] - center[0]) / BELT_RADIUS_X,
            (pos[1] - center[1]) / BELT_RADIUS_Y,
        )
        if abs(normalized - 1.0) > 0.04 or abs(pos[2] - CUBE_Z) > 0.05:
            raise RuntimeError(
                f"{load['type']} #{body} is off Conveyor {destination}"
            )
        if not object_is_upright(load["type"], ori):
            raise RuntimeError(
                f"{load['type']} #{body} is tilted on Conveyor {destination}"
            )
        positions.append(np.asarray(pos)[:2])
    nearest = float("inf")
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            distance = float(np.linalg.norm(positions[i] - positions[j]))
            nearest = min(nearest, distance)
            if distance < OBJECT_SEPARATION:
                raise RuntimeError(
                    f"Objects {i + 1} and {j + 1} overlap on "
                    f"Conveyor {destination}: {distance:.3f} m"
                )
    print(
        f"[PASS] ALL {expected} objects safely placed on Conveyor "
        f"{destination}", flush=True
    )
    if expected > 1:
        print(f"[PASS] Nearest object spacing: {nearest:.3f} m", flush=True)


#Start the next pickup as soon as the receiver takes ownership
def pass_entire_belt(source):
    target = "B" if source == "A" else "A"
    total = len(loads_on_belt(source))
    if not total or loads_on_belt(target):
        raise RuntimeError(
            f"Conveyor {source} must start loaded and Conveyor {target} empty"
        )
    print("\n" + "=" * 64, flush=True)
    print(
        f"FULL {source} -> {target} TRANSFER; {total} objects; "
        f"PICK NEXT AVAILABLE", flush=True
    )
    print("=" * 64, flush=True)
    spawn_pickup(source)
    for index in range(total):
        body, kind, interaction = receive_pickup(source)
        print(
            f"\n[HANDOFF] {source} -> {target}, object "
            f"{index + 1}/{total}: {kind} #{body}", flush=True
        )
        if source == "A":
            relative = perform_handoff_a_to_b(body, kind, interaction)
        else:
            relative = perform_handoff_b_to_a(body, kind, interaction)
        if loads_on_belt(source):
            spawn_pickup(source)
            print(
                f"[PIPELINE] Robot {source} starts the next pickup "
                f"while Robot {target} places the current load", flush=True
            )
        place_received_object(source, body, kind, interaction, relative)
        print(
            f"[PROGRESS] {source} -> {target}: "
            f"{index + 1}/{total} complete", flush=True
        )

    if ACTIVE_PICKUP is not None or READY_PICKUP is not None:
        raise RuntimeError("Background pickup remains active after the last object")
    verify_round(target, total)
    equalize_destination_spacing(target)
    verify_round(target, total)


#Check the custom solver against a known reachable joint pose.
def check_custom_ik():
    sample = np.array([0.12, 0.22, -0.08, -0.52, 0.10, 0.28, -0.13])
    for robot in (robot_a, robot_b):
        ghost = IK_COPY[robot]
        goal_position, goal_orientation = _fk_at(ghost, sample, ik_client)
        result = calculate_ik(robot, goal_position, goal_orientation)
        position, orientation = _fk_at(ghost, result, ik_client)
        position_error = float(np.linalg.norm(position - goal_position))
        orientation_difference = orientation_error(orientation, goal_orientation)
        print(f"Robot {robot_name(robot)} custom IK test: "
              f"{position_error:.4f} m, {orientation_difference:.4f} rad", flush=True)
        if (position_error > IK_ACCEPT_POSITION or
                orientation_difference > IK_ACCEPT_ORIENTATION):
            raise RuntimeError(f"Robot {robot_name(robot)} custom IK test failed")
    print("PASS: both robots solved with custom IK", flush=True)


if not DIRECT_MODE:

    starting_view = ("2" if "--side-camera" in sys.argv else
                     "5" if "--overhead" in sys.argv else
                     "3" if "--handoff-camera" in sys.argv else
                     "4" if "--placement-camera" in sys.argv else "1")
    switch_camera(starting_view)
    print("[CAMERA] Focus PyBullet window. 1=Full  2=Pickup  "
          "3=Handoff  4=Placement  5=Overhead  C=Next", flush=True)

failed = False
try:
    if "--ik-self-test" in sys.argv:
        check_custom_ik()
    elif "--standby-test" in sys.argv or "--reverse-standby-test" in sys.argv:
        belt = "B" if "--reverse-standby-test" in sys.argv else "A"
        for _ in pickup_generator(belt):
            step()
        print(
            f"PASS: Robot {belt} reached the pickup standby using custom IK",
            flush=True
        )
    else:
        shapes = OBJECT_SEQUENCE[:MAX_OBJECTS]
        for index, kind in enumerate(shapes):
            phase = 2 * math.pi * index / len(shapes)
            body = create_object(kind, source_path(elapsed, phase))
            SOURCE_LOADS[body] = {
                "phase_offset": phase, "type": kind,
                "orientation": [0, 0, 0, 1],
            }
        print("\n" + "=" * 64, flush=True)
        print("FINAL DUAL-ARM CONVEYOR TRANSFER: A -> B -> A", flush=True)
        print(f"Four-object order is flexible: {shapes}", flush=True)
        print(f"Joint speed {MAX_VELOCITY:.1f} rad/s, belt speed "
              f"{BELT_ANGULAR_SPEED:.2f} rad/s, motor move {MOVE_TIME:.2f} s", flush=True)
        print("Pickups overlap placements in both directions", flush=True)
        print("IK solver: custom damped least squares for planning and tracking", flush=True)
        print("All four objects return to Conveyor A after the B round", flush=True)
        print("=" * 64, flush=True)
        pass_entire_belt("A")
        if "--forward-only" not in sys.argv:
            #Clear Robot A out of the shared handoff area before reversing
            move_joints(robot_a, home_a)
            print("\n[RETURN] Starting full Conveyor B -> Conveyor A pass", flush=True)
            pass_entire_belt("B")
            print("\n[PROJECT COMPLETE] All shapes returned to Conveyor A", flush=True)
        else:
            print("\n[PROJECT COMPLETE] Forward-only transfer finished", flush=True)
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
    if (not DIRECT_MODE and "--ik-self-test" not in sys.argv and
            "--standby-test" not in sys.argv and
            "--reverse-standby-test" not in sys.argv and
            p.isConnected(physics_client)):
        print("Both conveyors remain animated for review. Ctrl+C quits.", flush=True)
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
