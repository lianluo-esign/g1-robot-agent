"""机动闪避：喷射推进器，以及侧闪、跳跃、滑铲的全身参考动作。

推进器对躯干施加有上限的外力和力矩（等效作用在全身质心），位移由物理引擎算出，不直接改坐标。
姿态由 SONIC 跟踪参考动作完成。跳跃默认只靠双腿，不用推进器。
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .sonic import ReferenceMotion, SonicTracker, heading, quat_mul
from .whole_body import rot

_D = SonicTracker.DEFAULT
FLAMES = ("left", "right", "back", "front", "down")


def _quat(roll=0.0, pitch=0.0):
    a, b = roll / 2, pitch / 2
    return quat_mul((np.cos(b), 0, np.sin(b), 0), (np.cos(a), np.sin(a), 0, 0))


@dataclass
class Burst:
    """一次喷射：seconds 内把质心平移 move（世界坐标，米），高度按 lift 关键点 [(时刻, 相对高度)] 变化。"""
    move: np.ndarray
    seconds: float
    lift: list
    tilt: list  # [(时刻, 侧倾, 俯仰)]，相对起始朝向


class Thrusters:
    SIDE, UP, TORQUE = 700.0, 600.0, 90.0  # 最大水平推力、升力（牛）和姿态力矩（牛·米）；机体重约 330 牛

    def __init__(self, model):
        self.body = model.body("torso_link").id
        self.root = model.body("pelvis").id
        self.mass = float(model.body_subtreemass[self.root])
        self.g = -float(model.opt.gravity[2])
        self.flames = {n: model.geom(f"flame_{n}").id for n in FLAMES}
        self.model, self.burst = model, None
        self.peak = 0.0

    def fire(self, data, burst: Burst):
        self.burst, self.t0, self.peak = burst, data.time, 0.0
        self.start = data.subtree_com[self.root].copy()
        self.face = heading(data.qpos[3:7])

    def off(self, data):
        if self.burst is not None:
            self.burst = None
            self._show(np.zeros(3), 0.0)

    def step(self, data):
        """每个物理步调用一次；外力槽由仿真在每步开始时清零。"""
        b = self.burst
        if b is None:
            return
        t = data.time - self.t0
        end = max(b.seconds, b.lift[-1][0])
        if t >= end:
            return self.off(data)
        u = min(1.0, t / b.seconds)
        s = u ** 3 * (10 - 15 * u + 6 * u * u)
        ds = 30 * u * u * (1 - u) ** 2 / b.seconds
        dds = 60 * u * (1 - u) * (1 - 2 * u) / b.seconds ** 2 if u < 1 else 0.0
        com, vel = data.subtree_com[self.root], self._velocity(data)
        force = np.zeros(3)
        move = np.asarray(b.move, float)
        force[:2] = self.mass * (move * dds + 12 * (move * ds - vel[:2]) + 40 * (self.start[:2] + move * s - com[:2]))
        n = np.linalg.norm(force[:2])
        force[:2] *= min(1.0, self.SIDE / max(n, 1e-6))
        T, Z = np.array(b.lift).T
        z, dz = np.interp(t, T, Z), (np.interp(t + 0.01, T, Z) - np.interp(t - 0.01, T, Z)) / 0.02
        force[2] = np.clip(self.mass * (self.g + 14 * (dz - vel[2]) + 70 * (self.start[2] + z - com[2])), 0, self.UP)
        tilt = np.array(b.tilt)
        want = quat_mul(self.face, _quat(*(np.interp(t, tilt[:, 0], tilt[:, k]) for k in (1, 2))))
        R = rot(data.qpos[3:7])
        err = np.zeros(3)
        mujoco.mju_subQuat(err, want, data.qpos[3:7])
        torque = R @ (220 * err - 22 * data.qvel[3:6])
        torque *= min(1.0, self.TORQUE / max(np.linalg.norm(torque), 1e-6))
        fade = np.clip((end - t) / 0.08, 0, 1)  # 收尾时渐弱，把体重平稳交还给双腿
        force, torque = force * fade, torque * fade
        self.peak = max(self.peak, float(np.linalg.norm(force)))
        data.xfrc_applied[self.body, :3] += force
        data.xfrc_applied[self.body, 3:] += torque + np.cross(com - data.xipos[self.body], force)
        self._show(rot(self.face).T @ force, fade)

    def _velocity(self, data):
        mujoco.mj_subtreeVel(self.model, data)
        return data.subtree_linvel[self.root]

    def _show(self, force, on):
        """喷焰朝推力的反方向，亮度随推力变化。"""
        f, up = force / self.SIDE, force[2] / self.UP
        level = {"left": -f[1], "right": f[1], "back": f[0], "front": -f[0], "down": up}
        for n, g in self.flames.items():
            self.model.geom_rgba[g, 3] = 0.85 * np.clip(level[n] * 2.5, 0, 1) * (on > 0)


class KeyMotion(ReferenceMotion):
    """由少量关键姿态插值得到的参考动作。keys: [(时刻, 骨盆高, 侧倾, 俯仰, 29 个关节角)]。"""

    def __init__(self, tracker, keys, burst=None, thrusters=None):
        super().__init__(tracker)
        self.keys, self.burst, self.thrusters = keys, burst, thrusters

    def start(self, data):
        super().start(data)
        if self.burst is not None:
            self.thrusters.fire(data, self.burst)

    def build(self, here):
        h = heading(here[3:7])
        up = rot(h).T @ rot(here[3:7])[:, 2]  # 起始倾斜
        first = [here[2], np.arcsin(np.clip(-up[1], -1, 1)), np.arctan2(up[0], up[2]), *here[7:]]
        T = np.array([0.0] + [k[0] for k in self.keys])
        V = np.array([first] + [[*k[1:4], *k[4]] for k in self.keys])
        t = np.arange(int(round(T[-1] * 50)) + 1) / 50
        v = np.stack([np.interp(t, T, V[:, j]) for j in range(V.shape[1])], 1)
        ref = np.repeat(here[None], len(t), axis=0)
        ref[:, 2], ref[:, 7:] = v[:, 0], v[:, 3:]
        for f, (roll, pitch) in zip(ref, v[:, 1:3]):
            f[3:7] = quat_mul(h, _quat(roll, pitch))
        return ref


def _legs(knee, pitch=0.0, arm=0.2, hip=None, ankle=None, spread=0.0, arm_out=0.2):
    """双腿对称的姿态；髋、踝缺省时按脚掌水平配平。"""
    q = _D.copy()
    hip = -knee * 0.5 - pitch if hip is None else hip
    for i, s in ((0, 1), (6, -1)):
        q[i], q[i + 1], q[i + 3] = hip, spread * s, knee
        q[i + 4] = -(knee + hip) - pitch if ankle is None else ankle
    q[15] = q[22] = arm
    q[16], q[23] = arm_out, -arm_out
    return q


# 侧闪：蜷身、向移动方向倾斜，落地屈膝缓冲
DODGE = dict(dist=1.1, seconds=0.5, hop=0.12, lean=0.35, tuck=1.2)


def dodge(tracker, thrusters, forward, left, yaw, p=DODGE):
    """forward、left 为机体方向的单位向量分量。"""
    T, d = p["seconds"], p["dist"]
    roll, pitch = -p["lean"] * left, p["lean"] * forward
    c, s = np.cos(yaw), np.sin(yaw)
    move = d * np.array([c * forward - s * left, s * forward + c * left])
    air = _legs(p["tuck"], 0.0, 0.5, spread=0.12, arm_out=0.5)
    land = _legs(0.9, 0.12, 0.3, spread=0.08, arm_out=0.4)
    keys = [(0.12, 0.76, roll, pitch, air), (T * 0.6, 0.76, roll * 0.6, pitch * 0.6, air), (T, 0.7, -roll * 0.2, 0.1, land),
            (T + 0.2, 0.68, 0, 0.12, land), (T + 0.55, 0.76, 0, 0, _D), (T + 0.7, 0.76, 0, 0, _D)]
    lift = [(0, 0), (0.12, p["hop"]), (T * 0.75, p["hop"]), (T + 0.12, -0.04)]
    tilt = [(0, 0, 0), (0.12, roll, pitch), (T * 0.6, roll * 0.6, pitch * 0.6), (T, 0, 0.05)]
    return KeyMotion(tracker, keys, Burst(move, T, lift, tilt), thrusters)


# 滑铲：后仰、一腿前伸一腿折叠，贴地向前滑，再由推进器托起、收腿站立。依次为：
# 距离、压低用时、滑行结束时刻、起身用时、质心下降量、后仰、前腿髋和膝、后腿髋和膝、肩
SLIDE = [2.855, 0.288, 0.99, 0.361, -0.435, -1.1, -1.161, 0.409, -0.371, 2.154, 0.538]


def slide(tracker, thrusters, yaw, p=SLIDE):
    dist, drop, end, rise, down, lean, hip1, knee1, hip2, knee2, arm = p
    q = _D.copy()
    q[0], q[3], q[4], q[6], q[7], q[9], q[10] = hip1, knee1, 0.0, hip2, -0.35, knee2, -0.3
    q[15], q[16], q[22], q[23] = arm, 0.5, arm, -0.5
    squat = _legs(1.6, 0.15, -0.4)
    up = end + rise
    keys = [(drop, 0.3, 0, lean, q), (end, 0.3, 0, lean, q), (end + rise * 0.6, 0.55, 0, 0.1, squat),
            (up, 0.7, 0, 0.1, _legs(0.9, 0.1)), (up + 0.35, 0.76, 0, 0, _D), (up + 0.5, 0.76, 0, 0, _D)]
    lift = [(0, 0), (drop, down), (end, down), (up, 0.0), (up + 0.15, -0.03)]
    tilt = [(0, 0, 0), (drop, 0, lean), (end, 0, lean), (end + rise * 0.6, 0, 0.08), (up, 0, 0.03)]
    move = dist * np.array([np.cos(yaw), np.sin(yaw)])
    return KeyMotion(tracker, keys, Burst(move, up, lift, tilt), thrusters)


# 跳跃（只靠双腿）。依次为：下蹲膝角、前倾、下蹲用时、停顿、蹬伸用时、蹬伸膝角、踝、摆臂、收腿膝和髋、空中时长、落地膝角、前倾
JUMP = [2.292, 0.385, 0.208, 0.068, 0.072, 0.0, 0.8, -1.675, 2.125, -0.375, 0.562, 1.873, 0.366]


def jump(tracker, p=JUMP):
    squat, lean, down, hold, push, knee, ankle, arm, tuck, hip, air, land, land_lean = p
    b = down + hold
    e = b + push
    f = e + air
    low = _legs(squat, lean, 0.9)
    return KeyMotion(tracker, [
        (down, 0.5, 0, lean, low), (b, 0.5, 0, lean, low), (e, 0.85, 0, 0.05, _legs(knee, 0.05, arm, ankle=ankle)),
        (e + air * 0.45, 0.95, 0, 0.1, _legs(tuck, 0.1, arm, hip=hip, ankle=0)), (f, 0.76, 0, 0.1, _legs(0.5, 0.1, -0.5)),
        (f + 0.2, 0.6, 0, land_lean, _legs(land, land_lean, 0)), (f + 0.75, 0.76, 0, 0, _D), (f + 1.1, 0.76, 0, 0, _D)])


def boost_jump(tracker, thrusters, move):
    """推进器助推的收腿跳。移动中来不及站稳下蹲时使用，同时刹车。move 为空中的水平位移（世界坐标）。"""
    air, land = _legs(2.1, 0.1, 0.4, hip=-1.3, ankle=-0.3, arm_out=0.5), _legs(0.9, 0.12, 0.3, spread=0.06, arm_out=0.4)
    keys = [(0.18, 0.9, 0, 0.1, air), (0.62, 0.95, 0, 0.1, air), (0.86, 0.72, 0, 0.1, land),
            (1.1, 0.68, 0, 0.12, land), (1.45, 0.76, 0, 0, _D), (1.6, 0.76, 0, 0, _D)]
    lift = [(0, 0), (0.35, 0.36), (0.6, 0.36), (0.98, -0.03)]
    return KeyMotion(tracker, keys, Burst(move, 0.8, lift, [(0, 0, 0.05), (0.98, 0, 0.05)]), thrusters)
