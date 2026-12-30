"""Low-level controller that converts Cartesian velocity commands into Panda joint torques (provided).

The policy controls the velocity of the robot's tool centre point (TCP).
This controller translates those commands into smooth robot movements
while keeping the robot within its workspace and joint limits.

Main features:

1. **Velocity control:** Limits the commanded speed and acceleration so the robot moves smoothly.
   Slows down near the cube and obstacles to avoid pushing too hard or moving too quickly.

2. **Workspace protection:** Slows the robot when approaching the workspace boundaries so it can
   stop safely before reaching them.

3. **Anti wind-up:** Prevents the robot from building up excessive force when its movement is
   blocked by an obstacle or another object.

4. **Hand orientation:** Automatically turns the hand towards the direction from the cube to the
   target. This keeps the camera facing the cube during pushing. The controller respects wrist joint
   limits and avoids turning the fingers into detected obstacles.

5. **Inverse kinematics:** Calculates the joint positions needed to reach the desired TCP position
   and hand orientation while respecting joint limits and velocity constraints.

6. **Smooth joint movements:** Uses a smooth trajectory between the current and desired joint
   positions: position and velocity stay continuous and the acceleration is bounded.

7. **Compliant torque control:** Calculates joint torques using the robot's dynamics, gravity
   compensation and feedback control. The joints remain compliant, allowing the robot to give way
   when it encounters an obstacle instead of pushing with excessive force.

8. **Gripper:** Keeps the gripper closed so the fingers can push the cube.

The controller uses only the robot's joint measurements, its kinematic and dynamic model and the scene
estimate reported by your perception (cube, target and obstacles, for the approach limit and the hand
orientation) - never the simulator's true state.

The velocity and acceleration limits are chosen so that the robot can push the cube smoothly and
stop together with it rather than allowing it to slide away.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from ..config import EnvConfig
from ..footprint import HAND_YAW_HOME, PUSHER_HALF, footprint_gap  # noqa: F401 - re-exported
from .scene import TCP_OFFSET_HAND, SceneIds

#: hand orientation of the Panda 'home' keyframe (hand z = -world z, fingers close along world x, camera side
#: towards world +y: hand yaw HAND_YAW_HOME)
R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
JOINT_LIMIT_MARGIN = 0.03   # [rad]
ROT_WEIGHT = 0.5            # weight of the orientation error relative to the position error [m/rad]
DAMPING = 0.02              # damped least squares lambda
NULL_GAIN = 0.2             # pull towards the nominal posture per IK iteration
MAX_IK_STEP = 0.15          # [rad] per IK iteration and joint
#: Franka Panda joint velocity limits [rad/s] (datasheet)
QD_LIMIT = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
#: fraction of QD_LIMIT the planned joint velocity may use (faster TCP commands are scaled down and re-planned)
QD_PLAN_FRACTION = 0.5
#: joint stiffness of the controller relative to the servo gains of panda.xml (compliant: a blocked arm presses
#: with about 10 % of the force a stiff position servo would build up for the same set-point error); the joint
#: damping is critical (2 sqrt(stiffness * inertia))
IMPEDANCE_SCALE = 0.1
BRAKE_MARGIN = 0.0005       # [m] the soft workspace limits stop the set-point this far before a face
# hand yaw (module docstring, 3.)
YAW_RATE_MAX = 1.5          # [rad/s]
YAW_ACCEL_MAX = 8.0         # [rad/s^2]
YAW_LIMIT_MARGIN = 0.1      # [rad] the yaw set-point keeps joint7 this far inside its (margin-reduced) range
YAW_UNWIND = math.radians(30.0)   # [rad] turn the long way round when the push direction is this far beyond a limit
YAW_UNWIND_RELEASE = math.radians(15.0)   # [rad] ... and keep turning until it is less than this beyond it
UNWIND_CLEARANCE = 0.04     # [m] ... if the fingers are at least this far from the cube (footprint gap)
UNWIND_KEEP = 0.02          # [m] ... and turn back to the limit if they come closer than this during the turn
YAW_HOLD_DISTANCE = 0.02    # [m] hold the yaw while the cube is this close to the target (direction undefined)
YAW_CLEARANCE = 0.005       # [m] a turn may not bring the fingers closer than this to an obstacle


def hand_rotation(hand_yaw: float) -> np.ndarray:
    """Rotation matrix of the hand pointing straight down with the given yaw (direction of the hand's x axis)."""
    a = hand_yaw - HAND_YAW_HOME
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R_DOWN


def hand_yaw_of(R: np.ndarray) -> float:
    """Yaw of a hand rotation matrix: angle of the hand's x axis in the table plane, in (-pi, pi]."""
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class CartesianController:
    """The controller described in the module docstring. Per control period: :meth:`set_target` (once, with the
    action), then :meth:`apply` before each of the ``n_substeps`` physics steps; :meth:`reset` after the simulator
    state was set and :meth:`hold` while settling after a reset."""

    def __init__(self, model: mujoco.MjModel, ids: SceneIds, cfg: EnvConfig) -> None:
        self.model, self.ids, self.cfg = model, ids, cfg
        self._kin = mujoco.MjData(model)           # private scratch data for kinematics (never stepped)
        self.kp = model.actuator_gainprm[ids.arm_act, 0].copy()
        self.kv = -model.actuator_biasprm[ids.arm_act, 2].copy()
        self.k_imp = IMPEDANCE_SCALE * self.kp                  # joint stiffness of the controller
        self.d_imp = np.zeros(7)                                # critical damping, updated every control period
        # the implicit integrator treats the servo damping kv implicitly: it acts like an extra inertia kv * dt
        self._implicit_inertia = self.kv * model.opt.timestep
        self._mass = np.zeros((model.nv, model.nv))
        self.joint_damping = model.dof_damping[ids.arm_dof].copy()
        jids = [model.dof_jntid[d] for d in ids.arm_dof]
        self.q_low = model.jnt_range[jids, 0] + JOINT_LIMIT_MARGIN
        self.q_high = model.jnt_range[jids, 1] - JOINT_LIMIT_MARGIN
        self.q_nominal = model.key_qpos[0][ids.arm_qpos].copy() if model.nkey else np.zeros(7)
        self.tcp_low = np.asarray(cfg.tcp_low, dtype=float)
        self.tcp_high = np.asarray(cfg.tcp_high, dtype=float)
        n = cfg.n_substeps
        self._h, self._dh, self._ddh = self._hermite_basis((np.arange(n) + 1.0) / n)
        self._ff = np.zeros((n, 7))
        self._damp2 = (DAMPING ** 2) * np.eye(6)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self.v_max = cfg.max_step * cfg.control_hz      # [m/s] TCP speed for |a_i| = 1 (also bounds the norm)
        self.a_max = cfg.max_accel                      # [m/s^2] bound of the set-point acceleration
        self.p_set = np.zeros(3)                        # Cartesian TCP set-point at the end of the period
        self.v_cmd = np.zeros(3)                        # commanded TCP velocity at the end of the period
        self.v_cmd_prev = np.zeros(3)                   # v_cmd of the previous period (diagnostics only)
        self.yaw_set = HAND_YAW_HOME                    # hand yaw set-point at the end of the period [rad, unwrapped]
        self.yaw_rate = 0.0                             # commanded yaw rate at the end of the period [rad/s]
        self._unwinding = False                         # turning the long way round (YAW_UNWIND)
        self.q_des = self.q_nominal.copy()
        self.qd_des = np.zeros(7)
        self._q_prev = self.q_des.copy()
        self._qd_prev = np.zeros(7)

    def tcp_from_data(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """TCP position (3,) and hand rotation matrix (3, 3) of a data whose kinematics are up to date."""
        R = data.xmat[self.ids.hand_body].reshape(3, 3)
        return data.xpos[self.ids.hand_body] + TCP_OFFSET_HAND * R[:, 2], R.copy()

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics of the arm joint vector ``q`` (7,) on the private copy."""
        self._kin.qpos[self.ids.arm_qpos] = q
        mujoco.mj_kinematics(self.model, self._kin)
        return self.tcp_from_data(self._kin)

    def _ik_iteration(self, q: np.ndarray, p_target: np.ndarray, R_target: np.ndarray) -> tuple[np.ndarray, float]:
        """One damped-least-squares step from ``q`` towards the TCP pose ``(p_target, R_target)``, clipped to the
        joint limits; returns ``(new q, pose error norm before the step)``."""
        p, R = self.fk(q)
        mujoco.mj_comPos(self.model, self._kin)
        mujoco.mj_jac(self.model, self._kin, self._jacp, self._jacr, p, self.ids.hand_body)
        # 0.5 * sum_j R[:, j] x R_target[:, j] (orientation error), written out for speed
        e_rot = 0.5 * np.sum(R[[1, 2, 0]] * R_target[[2, 0, 1]] - R[[2, 0, 1]] * R_target[[1, 2, 0]], axis=1)
        err = np.concatenate([p_target - p, ROT_WEIGHT * e_rot])
        J = np.vstack([self._jacp[:, self.ids.arm_dof], ROT_WEIGHT * self._jacr[:, self.ids.arm_dof]])
        # damped least squares with a null-space pull n: dq = J+ err + (I - J+ J) n, J+ = J^T (J J^T + lambda^2 I)^-1
        n = NULL_GAIN * (self.q_nominal - q)
        x = np.linalg.solve(J @ J.T + self._damp2, np.stack([err, J @ n], axis=1))
        dq = np.clip(J.T @ (x[:, 0] - x[:, 1]) + n, -MAX_IK_STEP, MAX_IK_STEP)
        return np.clip(q + dq, self.q_low, self.q_high), float(np.linalg.norm(err))

    def solve_ik(self, p_target: np.ndarray, q_init: np.ndarray | None = None, iters: int = 200,
                 tol: float = 1e-5, hand_yaw: float = HAND_YAW_HOME) -> tuple[np.ndarray, float]:
        """Joint vector for a TCP position with the hand pointing down at ``hand_yaw``; returns ``(q, final
        error)``."""
        q = (self.q_nominal if q_init is None else np.asarray(q_init, dtype=float)).copy()
        R_target = hand_rotation(hand_yaw)
        err = np.inf
        for _ in range(iters):
            q, err = self._ik_iteration(q, np.asarray(p_target, dtype=float), R_target)
            if err < tol:
                break
        return q, err

    def reset(self, data: mujoco.MjData) -> None:
        """Start holding the current configuration (call after the simulator state was set)."""
        self.q_des = data.qpos[self.ids.arm_qpos].copy()
        self._q_prev = self.q_des.copy()
        self.qd_des = np.zeros(7)
        self._qd_prev = np.zeros(7)
        self.v_cmd = np.zeros(3)
        self.v_cmd_prev = np.zeros(3)
        p, R = self.tcp_from_data(data)
        self.p_set = p.copy()
        self.yaw_set = hand_yaw_of(R)
        self.yaw_rate = 0.0
        self._unwinding = False
        self._prepare_period(data)

    def clip_to_workspace(self, p: np.ndarray) -> np.ndarray:
        """Clip a TCP set-point to the box ``tcp_low..tcp_high`` and the radius ``tcp_max_radius``."""
        p = np.clip(np.asarray(p, dtype=float), self.tcp_low, self.tcp_high)
        r = float(np.hypot(p[0], p[1]))
        if r > self.cfg.tcp_max_radius:
            p[:2] *= self.cfg.tcp_max_radius / r
        return p

    def _brake_cap(self, d: np.ndarray | float, v_old: np.ndarray | float) -> np.ndarray:
        """Largest new velocity towards a limit at distance ``d`` (current velocity towards it ``v_old``) after which
        the set-point can still stop before the limit with the deceleration ``max_accel``: the position after this
        period plus the stopping distance ``v^2 / (2 max_accel)`` stays below ``d - BRAKE_MARGIN``. Never below
        ``v_old - max_accel * dt`` (full braking)."""
        a, T = self.a_max, self.cfg.control_dt
        inner = T * T / 4.0 + 2.0 * (np.asarray(d, dtype=float) - BRAKE_MARGIN - T * np.asarray(v_old) / 2.0) / a
        cap = a * (-T / 2.0 + np.sqrt(np.maximum(inner, 0.0)))
        return np.maximum(np.where(inner >= 0.0, cap, -np.inf), np.asarray(v_old) - a * T)

    def _follow(self, v_des: np.ndarray) -> np.ndarray:
        """New commanded velocity: towards ``v_des`` with at most ``max_accel`` (Euclidean norm), braking in time
        for the faces of the TCP box and the reach radius (soft workspace limits; braking has priority)."""
        a, T, p, v_old = self.a_max, self.cfg.control_dt, self.p_set, self.v_cmd
        hi = self._brake_cap(self.tcp_high - p, v_old)
        lo = -self._brake_cap(p - self.tcp_low, -v_old)
        dv = np.clip(v_des, lo, hi) - v_old
        n = float(np.linalg.norm(dv))
        if n > a * T:
            dv *= a * T / n
        v = v_old + dv
        capped = (v > hi) | (v < lo)
        r = float(np.hypot(p[0], p[1]))
        u = np.array([p[0], p[1], 0.0]) / max(r, 1e-9)
        cap_r = float(self._brake_cap(self.cfg.tcp_max_radius - r, float(v_old @ u)))
        if float(v @ u) > cap_r:
            v -= (float(v @ u) - cap_r) * u
            capped[:2] = True
        v = np.clip(v, lo, hi)
        if capped.any():          # the braking axes keep their change, the others share the rest of the budget
            dv = v - v_old
            budget = math.sqrt(max((a * T) ** 2 - float(np.sum(dv[capped] ** 2)), 0.0))
            n_free = float(np.linalg.norm(dv[~capped]))
            if n_free > budget:
                dv[~capped] *= budget / n_free
            v = v_old + dv
        return v

    def approach_limit(self, v: np.ndarray, objects) -> np.ndarray:
        """Gradual approach: limit the velocity component towards each object (``(centre_xy, half_xy, yaw)``
        footprints: the perceived cube, the obstacles) to ``contact_speed + (v_max - contact_speed) *
        clip(gap / slowdown_distance, 0, 1)``, with ``gap`` = :func:`footprint_gap` of the set-point. Motion
        past or away from an object is not limited."""
        v = v.copy()
        vc, dist = self.cfg.contact_speed, self.cfg.slowdown_distance
        for center, half, yaw in objects:
            gap, u = footprint_gap(self.p_set[:2], self.yaw_set, center, half, yaw)
            v_toward = float(v[:2] @ u)
            cap = vc + (self.v_max - vc) * min(max(gap / dist, 0.0), 1.0)
            if v_toward > cap:
                v[:2] -= (v_toward - cap) * u
        return v

    def yaw_range(self) -> tuple[float, float]:
        """Yaw set-points reachable from the current one without taking ``joint7`` closer than
        ``YAW_LIMIT_MARGIN`` to its limits (with the hand pointing down the yaw turns opposite to ``joint7``)."""
        q7 = float(self.q_des[6])
        lo = self.yaw_set - (self.q_high[6] - YAW_LIMIT_MARGIN - q7)
        hi = self.yaw_set + (q7 - self.q_low[6] - YAW_LIMIT_MARGIN)
        return min(lo, self.yaw_set), max(hi, self.yaw_set)

    def yaw_target(self, p_xy: np.ndarray, scene=None) -> float:
        """The yaw the hand turns to (unwrapped, within :meth:`yaw_range`) for the TCP at ``p_xy`` and the reported
        ``scene`` = ``(cube_xy, cube_yaw, target_xy)``: the push direction from the cube towards the target, the
        short way round unless a wrist limit is in the way (see the module docstring, 3.). Holds the current yaw
        without a scene or while the cube is within ``YAW_HOLD_DISTANCE`` of the target."""
        if scene is None:
            self._unwinding = False
            return self.yaw_set
        cube_xy, cube_yaw, target_xy = scene
        d = np.asarray(target_xy, dtype=float)[:2] - np.asarray(cube_xy, dtype=float)[:2]
        if not np.all(np.isfinite(d)) or float(np.hypot(d[0], d[1])) < YAW_HOLD_DISTANCE:
            return self.yaw_set
        lo, hi = self.yaw_range()
        near = self.yaw_set + _wrap(math.atan2(d[1], d[0]) - self.yaw_set)     # the short way round
        if lo <= near <= hi:
            self._unwinding = False
            return near
        beyond = near - hi if near > hi else lo - near                         # past the wrist limit
        far = near - math.copysign(2.0 * math.pi, near - self.yaw_set)          # the long way round
        half = 0.5 * self.cfg.cube_size
        gap = footprint_gap(p_xy, self.yaw_set, cube_xy, (half, half), cube_yaw)[0]
        if self._unwinding:
            go = beyond > YAW_UNWIND_RELEASE and gap >= UNWIND_KEEP
        else:
            go = beyond > YAW_UNWIND and gap >= UNWIND_CLEARANCE
        self._unwinding = bool(go and lo <= far <= hi)
        return far if self._unwinding else float(np.clip(near, lo, hi))

    def _turn(self, p_xy: np.ndarray, scene, obstacles) -> tuple[float, float]:
        """Yaw set-point and yaw rate at the end of the next period: time-optimal towards :meth:`yaw_target` with
        ``YAW_RATE_MAX`` / ``YAW_ACCEL_MAX``; if that would turn the fingers into one of the ``obstacles``
        (footprints), full braking instead, and a stop if even that would."""
        T, a = self.cfg.control_dt, YAW_ACCEL_MAX
        e = self.yaw_target(p_xy, scene) - self.yaw_set
        w_old = self.yaw_rate
        w_des = math.copysign(min(YAW_RATE_MAX, math.sqrt(1.6 * a * abs(e)), abs(e) / T), e)
        w_brake = w_old - math.copysign(min(abs(w_old), a * T), w_old)
        for w_new in (w_old + float(np.clip(w_des - w_old, -a * T, a * T)), w_brake):
            yaw_new = self.yaw_set + 0.5 * T * (w_old + w_new)
            if all(self._turn_clear(p_xy, yaw_new, obj) for obj in obstacles):
                return yaw_new, w_new
        return self.yaw_set, 0.0

    def _turn_clear(self, p_xy: np.ndarray, yaw_new: float, obj) -> bool:
        """Turning to ``yaw_new`` keeps the fingers clear of the footprint ``obj``: the gap does not shrink, or it
        stays above ``YAW_CLEARANCE``."""
        center, half, yaw = obj
        g_old = footprint_gap(p_xy, self.yaw_set, center, half, yaw)[0]
        g_new = footprint_gap(p_xy, yaw_new, center, half, yaw)[0]
        return g_new >= g_old - 1e-9 or g_new >= YAW_CLEARANCE

    def set_target(self, data: mujoco.MjData, action: np.ndarray, ik_iters: int = 3, objects=(),
                   scene=None, obstacles=()) -> None:
        """Plan the next control period from a normalised action ``a`` (3,) in [-1, 1]: desired TCP velocity
        ``a * v_max``, limited near ``objects`` (:meth:`approach_limit`: footprints of the reported cube and
        obstacles) and followed with bounded acceleration; the hand turns its camera side to the push direction of
        ``scene`` = ``(cube_xy, cube_yaw, target_xy)``, the reported cube and target (``None``: hold the yaw),
        without turning the fingers into ``obstacles`` (footprints). See the module docstring."""
        T = self.cfg.control_dt
        v_des = np.clip(np.asarray(action, dtype=float), -1.0, 1.0) * self.v_max
        speed = float(np.linalg.norm(v_des))
        if speed > self.v_max:            # speed limit v_max in every direction (also diagonally)
            v_des *= self.v_max / speed
        v_des = self.approach_limit(v_des, objects)
        # anti wind-up: a blocked TCP (tracking error > max_lead) does not let the set-point run away; it is pulled
        # back to max_lead ahead of the measured TCP and does not advance further in that direction
        p_meas = self.tcp_from_data(data)[0]
        err = self.p_set - p_meas
        n = float(np.linalg.norm(err))
        blocked = err / n if n > self.cfg.max_lead else None
        if blocked is not None:
            self.p_set = p_meas + blocked * self.cfg.max_lead
            self.v_cmd = self.v_cmd - max(0.0, float(self.v_cmd @ blocked)) * blocked
            v_des = v_des - max(0.0, float(v_des @ blocked)) * blocked
        v_new = self._follow(v_des)
        p_new, v_new = self._clip(self.p_set + 0.5 * T * (self.v_cmd + v_new), v_new)
        yaw_new, w_new = self._turn(p_new[:2], scene, obstacles)
        q, qd = self._plan_joints(p_new, v_new, yaw_new, w_new, ik_iters)
        scale = float(np.max(np.abs(qd) / (QD_PLAN_FRACTION * QD_LIMIT)))
        if scale > 1.0:   # too fast for the joints here (e.g. near the reach limit): slow down and re-plan
            v_new, w_new = v_new / scale, w_new / scale
            p_new, v_new = self._clip(self.p_set + 0.5 * T * (self.v_cmd + v_new), v_new)
            yaw_new = self.yaw_set + 0.5 * T * (self.yaw_rate + w_new) if w_new != 0.0 else yaw_new
            q, qd = self._plan_joints(p_new, v_new, yaw_new, w_new, ik_iters)
            scale = float(np.max(np.abs(qd) / (QD_PLAN_FRACTION * QD_LIMIT)))
            qd = qd / max(scale, 1.0)
        self.yaw_set, self.yaw_rate = yaw_new, w_new
        self.v_cmd_prev, self.v_cmd, self.p_set = self.v_cmd, v_new, p_new
        self._q_prev, self._qd_prev = self.q_des.copy(), self.qd_des.copy()
        self.q_des, self.qd_des = q, qd
        self._prepare_period(data)

    def _clip(self, p: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Hard workspace clip of a new set-point ``p`` with velocity ``v`` (a safety net: the soft limits normally
        keep the set-point inside); the velocity loses its components across the clipped faces / out of the reach
        radius."""
        v = np.asarray(v, dtype=float).copy()
        p_clip = self.clip_to_workspace(p)
        v = np.where(np.abs(p_clip - p) > 1e-9, 0.0, v)
        r = float(np.hypot(p_clip[0], p_clip[1]))
        if r >= self.cfg.tcp_max_radius - 1e-9:
            u = np.array([p_clip[0] / r, p_clip[1] / r, 0.0])
            v -= max(0.0, float(v @ u)) * u
        return p_clip, v

    def _plan_joints(self, p: np.ndarray, v: np.ndarray, yaw: float, yaw_rate: float,
                     ik_iters: int) -> tuple[np.ndarray, np.ndarray]:
        """Joint set-point for the TCP set-point ``p`` and hand yaw ``yaw`` (IK from the previous joint set-point)
        and the joint velocity there: the joint motion of the same IK when the set-point keeps moving with ``v`` and
        turning with ``yaw_rate`` for one more period (consistent with the null-space motion of the IK)."""
        T = self.cfg.control_dt
        q = self.q_des.copy()
        R = hand_rotation(yaw)
        for _ in range(ik_iters):
            q, _ = self._ik_iteration(q, p, R)
        q_next = q.copy()
        p_next = p + T * v           # not clipped: only the direction and speed of the motion matter here
        R_next = hand_rotation(yaw + T * yaw_rate)
        for _ in range(ik_iters):
            q_next, _ = self._ik_iteration(q_next, p_next, R_next)
        return q, (q_next - q) / T

    @staticmethod
    def _hermite_basis(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cubic Hermite basis (rows: values of s) for the coefficients ``[q0, T v0, q1, T v1]`` and its first and
        second derivatives with respect to s."""
        s = np.asarray(s, dtype=float).reshape(-1, 1)
        s2, s3 = s * s, s * s * s
        h = np.hstack([2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s, -2 * s3 + 3 * s2, s3 - s2])
        dh = np.hstack([6 * s2 - 6 * s, 3 * s2 - 4 * s + 1, -6 * s2 + 6 * s, 3 * s2 - 2 * s])
        ddh = np.hstack([12 * s - 6, 6 * s - 4, -12 * s + 6, 6 * s - 2])
        return h, dh, ddh

    def reference(self, s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Joint reference position, velocity and acceleration at the fraction ``s`` in [0, 1] of the current control
        period (cubic Hermite spline between the previous and the new joint set-point and velocity). For inspection
        and tests: :meth:`apply` uses the same spline, pre-computed per physics step by :meth:`_prepare_period`."""
        T = self.cfg.control_dt
        h, dh, ddh = self._hermite_basis(np.array([s]))
        P = np.stack([self._q_prev, T * self._qd_prev, self.q_des, T * self.qd_des])
        return (h @ P)[0], (dh @ P)[0] / T, (ddh @ P)[0] / (T * T)

    def _prepare_period(self, data: mujoco.MjData) -> None:
        """Pre-compute the state-independent part of the joint torques of every physics step of the period: joint
        impedance towards the reference, inertia ``M(q) qdd_ref`` (inertia of the period start), the joints' viscous
        friction and the servo damping that MuJoCo integrates implicitly (an extra inertia ``kv * dt``)."""
        T, dof = self.cfg.control_dt, self.ids.arm_dof
        mujoco.mj_fullM(self.model, data, self._mass)
        m_arm = self._mass[np.ix_(dof, dof)] + np.diag(self._implicit_inertia)
        self.d_imp = 2.0 * np.sqrt(self.k_imp * np.diag(m_arm))      # critically damped joint impedance
        P = np.stack([self._q_prev, T * self._qd_prev, self.q_des, T * self.qd_des])
        q_ref, qd_ref, qdd_ref = self._h @ P, (self._dh @ P) / T, (self._ddh @ P) / (T * T)
        self._ff = self.k_imp * q_ref + (self.d_imp + self.joint_damping) * qd_ref + qdd_ref @ m_arm.T

    def apply(self, data: mujoco.MjData, substep: int) -> None:
        """Write the actuator commands for physics sub-step ``substep`` (0-based) of the current control period:
        ``tau = k (q_ref - q) + d (qd_ref - qd) + M qdd_ref + bias + friction``, sent through the position servo."""
        dof = self.ids.arm_dof
        q, qd = data.qpos[self.ids.arm_qpos], data.qvel[dof]
        tau = self._ff[substep] - self.k_imp * q - self.d_imp * qd + data.qfrc_bias[dof]
        # the position servo applies kp (ctrl - q) - kv qd: this ctrl makes it apply exactly tau
        data.ctrl[self.ids.arm_act] = q + (tau + self.kv * qd) / self.kp
        data.ctrl[self.ids.grip_act] = 0.0   # fingers closed

    def hold(self, data: mujoco.MjData) -> None:
        """Hold ``q_des`` with the stiff position servos plus gravity compensation (no impedance, zero velocity);
        used while settling after a reset."""
        bias = data.qfrc_bias[self.ids.arm_dof]
        data.ctrl[self.ids.arm_act] = self.q_des + bias / self.kp
        data.ctrl[self.ids.grip_act] = 0.0
