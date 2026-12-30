"""The MuJoCo scene: a Franka Panda on a table, one cube, a target marker and up to three obstacles.

The robot model (``panda.xml`` from MuJoCo Menagerie, see :mod:`panda_rl.paths`) is loaded **unchanged** with
:class:`mujoco.MjSpec`; the table, the cube, the target marker, the obstacle boxes, lights and the scene camera are
added around it in memory. Nothing is written to the robot folder.

Cameras: ``overview`` (added here, the standard scene view) and ``wrist_camera`` - the hand-in-eye camera that is
already part of the robot model (mounted on the ``hand`` body of ``panda.xml``); it is used as it is.

Obstacles: :data:`MAX_OBSTACLES` static boxes ``obstacle_0..2`` of the world body. The environment moves them to
their positions of the episode (``model.geom_pos``) and parks unused ones out of sight below the table top.

Layout (world = robot base frame, metres): x forward, y left, z up; the table top is the plane z = 0 and the robot
base (body ``link0``) stands on it at the origin. Robot joints come first in ``qpos`` (7 arm + 2 finger joints),
followed by the cube's free joint (position xyz, quaternion wxyz).
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ..config import FINGERTIP_BELOW_TCP, MAX_OBSTACLES  # noqa: F401  (re-exported)
from ..paths import panda_xml
from ..perception.types import CUBE_RGBA, FLOOR_RGBA, OBSTACLE_RGBA, TABLE_RGBA, TARGET_RGBA

#: names used in the compiled model
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("finger_joint1", "finger_joint2")
ARM_ACTUATORS = tuple(f"actuator{i}" for i in range(1, 8))
GRIPPER_ACTUATOR = "actuator8"
HAND_BODY = "hand"
CUBE_BODY, CUBE_JOINT, CUBE_GEOM = "cube", "cube_free", "cube_geom"
TARGET_GEOM, TABLE_GEOM = "target_marker", "table_top"
OBSTACLE_GEOMS = tuple(f"obstacle_{i}" for i in range(MAX_OBSTACLES))
#: where unused obstacles wait: under the table top, out of view and out of reach
OBSTACLE_PARKING = (0.45, 0.0, -0.30)
#: cameras: the scene view added here and the hand-in-eye camera of the robot model (panda.xml, body "hand")
SCENE_CAMERA, WRIST_CAMERA = "overview", "wrist_camera"
#: tool centre point: on the hand z axis, between the finger pads (MuJoCo Menagerie Panda)
TCP_OFFSET_HAND = 0.1034

TABLE_HALF = (0.55, 0.65, 0.02)      # half sizes of the table-top box
TABLE_CENTER = (0.45, 0.0, -0.02)    # top surface at z = 0
TABLE_FRICTION = 0.3                 # below the cube's, so the cube's (randomised) friction decides (MuJoCo: max)


@dataclass(frozen=True)
class SceneIds:
    """Indices into the compiled model, resolved once."""

    arm_qpos: np.ndarray       # (7,) qpos addresses of the arm joints
    arm_dof: np.ndarray        # (7,) dof addresses of the arm joints
    finger_qpos: np.ndarray    # (2,)
    arm_act: np.ndarray        # (7,) actuator ids
    grip_act: int
    hand_body: int
    cube_body: int
    cube_qpos: int             # first qpos address of the cube free joint (7 values)
    cube_dof: int              # first dof address of the cube free joint (6 values)
    cube_geom: int
    target_geom: int
    table_geom: int
    obstacle_geoms: np.ndarray  # (MAX_OBSTACLES,) geom ids of the obstacle boxes
    robot_geoms: frozenset      # collision geoms of the robot (all bodies of panda.xml)
    scene_camera: int
    wrist_camera: int


def build_model(cube_size: float = 0.05, physics_dt: float = 0.002,
                obstacle_half_size: tuple = (0.03, 0.03, 0.025)) -> mujoco.MjModel:
    """Compile the scene. Cube mass/friction, the target and the obstacle positions are set per episode by the
    environment."""
    spec = mujoco.MjSpec.from_file(str(panda_xml()))
    spec.option.timestep = physics_dt
    wb = spec.worldbody

    wb.add_light(name="key_light", pos=[0.4, -0.6, 1.6], dir=[0.0, 0.4, -1.0], diffuse=[0.6, 0.6, 0.6],
                 castshadow=False)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3.0, 3.0, 0.05], pos=[0.0, 0.0, -0.75],
                rgba=list(FLOOR_RGBA), contype=0, conaffinity=0)
    wb.add_geom(name=TABLE_GEOM, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(TABLE_HALF), pos=list(TABLE_CENTER),
                rgba=list(TABLE_RGBA), friction=[TABLE_FRICTION, 0.005, 0.0001])
    wb.add_geom(name=TARGET_GEOM, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.05, 0.0005, 0.0],
                pos=[0.6, 0.0, 0.0006], rgba=list(TARGET_RGBA), contype=0, conaffinity=0)
    h = cube_size / 2.0
    cube = wb.add_body(name=CUBE_BODY, pos=[0.5, 0.0, h])
    cube.add_freejoint(name=CUBE_JOINT)
    cube.add_geom(name=CUBE_GEOM, type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, h], rgba=list(CUBE_RGBA),
                  mass=0.2, friction=[0.5, 0.005, 0.0001], condim=4)
    for name in OBSTACLE_GEOMS:          # static boxes (world body): immovable, collide with the cube and the fingers
        wb.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(obstacle_half_size),
                    pos=list(OBSTACLE_PARKING), rgba=list(OBSTACLE_RGBA), friction=[0.5, 0.005, 0.0001], condim=3)
    if spec.camera(WRIST_CAMERA) is None:
        raise RuntimeError(f"the robot model {panda_xml()} has no camera {WRIST_CAMERA!r} (hand-in-eye camera)")
    wb.add_camera(name=SCENE_CAMERA, pos=[1.35, -0.75, 0.75], xyaxes=[0.5, 0.866, 0.0, -0.35, 0.2, 0.915])

    # the robot's 'home' keyframe covers the 9 robot joints only: append the cube's free joint
    for key in spec.keys:
        key.qpos = list(key.qpos) + [0.5, 0.0, h, 1.0, 0.0, 0.0, 0.0]
    return spec.compile()


def resolve_ids(model: mujoco.MjModel) -> SceneIds:
    """Look up the indices of the joints, actuators, bodies, geoms and cameras of the compiled scene by name."""
    def jid(name: str) -> int:
        return model.joint(name).id

    arm = [jid(n) for n in ARM_JOINTS]
    cube_j = jid(CUBE_JOINT)
    robot_root = model.body("link0").id
    robot_bodies = {b for b in range(model.nbody) if model.body_rootid[b] == robot_root}
    robot_geoms = frozenset(g for g in range(model.ngeom) if model.geom_bodyid[g] in robot_bodies
                            and (model.geom_contype[g] or model.geom_conaffinity[g]))
    return SceneIds(
        arm_qpos=np.array([model.jnt_qposadr[j] for j in arm]),
        arm_dof=np.array([model.jnt_dofadr[j] for j in arm]),
        finger_qpos=np.array([model.jnt_qposadr[jid(n)] for n in FINGER_JOINTS]),
        arm_act=np.array([model.actuator(n).id for n in ARM_ACTUATORS]),
        grip_act=model.actuator(GRIPPER_ACTUATOR).id,
        hand_body=model.body(HAND_BODY).id,
        cube_body=model.body(CUBE_BODY).id,
        cube_qpos=int(model.jnt_qposadr[cube_j]),
        cube_dof=int(model.jnt_dofadr[cube_j]),
        cube_geom=model.geom(CUBE_GEOM).id,
        target_geom=model.geom(TARGET_GEOM).id,
        table_geom=model.geom(TABLE_GEOM).id,
        obstacle_geoms=np.array([model.geom(n).id for n in OBSTACLE_GEOMS]),
        robot_geoms=robot_geoms,
        scene_camera=model.camera(SCENE_CAMERA).id,
        wrist_camera=model.camera(WRIST_CAMERA).id,
    )
