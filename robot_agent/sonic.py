"""NVIDIA GEAR-SONIC：通用全身动作控制器。

Planner：按"动作模式 + 方向 + 速度"生成未来 1~2 秒的全身参考动作（跑、爬、跪、拳击等）。
SonicTracker：50Hz 跟踪参考动作，输出 29 个关节的目标角度。参考动作来自 Planner 或动作片段。
接口依据 GR00T-WholeBodyControl 仓库的 docs/source/references 和 gear_sonic_deploy 源码。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .whole_body import N, THIRD, load, rot

MODELS = THIRD / "GEAR-SONIC"
CLIPS = THIRD / "GR00T-WholeBodyControl/gear_sonic_deploy/reference/example"

# SONIC 内部使用 IsaacLab 关节顺序：LAB[i] 为第 i 个关节在 MuJoCo 中的下标
LAB = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28])

# 电机型号决定增益（policy_parameters.hpp）：(转子惯量, 最大力矩, 增益倍数)
_A, _B, _C, _D = (0.025101925, 139, 1), (0.010177520, 88, 1), (0.003609725, 25, 1), (0.00425, 5, 1)
_C2 = (0.003609725, 25, 2)
_MOTORS = [_A, _A, _B, _A, _C2, _C2] * 2 + [_B, _C2, _C2] + [_C, _C, _C, _C, _C, _D, _D] * 2
_W = 20 * np.pi


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def heading(q):
    """只保留绕竖直轴的旋转。"""
    h = np.array([q[0], 0, 0, q[3]])
    return h / max(np.linalg.norm(h), 1e-9)


def lerp_pose(a, b, w):
    """在 qpos 帧之间插值；w 可为标量或 (T, 1)。"""
    b = np.array(b, float)
    flip = np.sum(a[..., 3:7] * b[..., 3:7], axis=-1, keepdims=True) < 0
    b[..., 3:7] = np.where(flip, -b[..., 3:7], b[..., 3:7])
    out = (1 - w) * a + w * b
    out[..., 3:7] /= np.linalg.norm(out[..., 3:7], axis=-1, keepdims=True)
    return out


def resample(frames, src_hz, dst_hz=50.0):
    t = np.arange(int(len(frames) / src_hz * dst_hz)) * src_hz / dst_hz
    i = np.minimum(t.astype(int), len(frames) - 1)
    return lerp_pose(frames[i], frames[np.minimum(i + 1, len(frames) - 1)], (t - i)[:, None])


class Planner:
    def __init__(self):
        self.net = load(MODELS / "planner_sonic.onnx", threads=8)
        self.seed = 1234

    def __call__(self, context, mode, move, face, speed=-1.0, height=-1.0) -> np.ndarray:
        """context: 4 帧 30Hz qpos；move/face: 世界坐标方向。返回 50Hz 的 qpos 序列 (T, 36)。"""
        def f(x, shape):
            return np.asarray(x, np.float32).reshape(shape)
        out, n = self.net.run(None, {
            "context_mujoco_qpos": f(context, (1, 4, 36)), "target_vel": f(speed, 1), "height": f(height, 1),
            "mode": np.array([mode]), "movement_direction": f([*move, 0], (1, 3)),
            "facing_direction": f([*face, 0], (1, 3)), "random_seed": np.array([self.seed]),
            "has_specific_target": np.zeros((1, 1), np.int64), "specific_target_positions": f(np.zeros(12), (1, 4, 3)),
            "specific_target_headings": f(np.zeros(4), (1, 4)), "allowed_pred_num_tokens": np.ones((1, 11), np.int64)})
        n = int(np.squeeze(n))
        if not np.isfinite(out[0, :n]).all():
            raise FloatingPointError("规划器输出无效")
        return resample(out[0, :n].astype(float), 30.0)


class SonicTracker:
    _arm = np.array([m[0] for m in _MOTORS])
    _mul = np.array([m[2] for m in _MOTORS])
    KP = _arm * _W ** 2 * _mul
    KD = 4 * _arm * _W * _mul
    SCALE = 0.25 * np.array([m[1] for m in _MOTORS]) / (_arm * _W ** 2)
    DEFAULT = np.array([-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0]
                       + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0])

    def __init__(self):
        self.encoder = load(MODELS / "model_encoder.onnx")
        self.decoder = load(MODELS / "model_decoder.onnx")
        self.last = -1.0
        self.arms, self.arm_weight = None, 0.0  # 用指定的双臂角度（14 个）替换参考动作中的手臂

    def start(self, data, ref):
        self.set_reference(ref)
        if not 0 <= data.time - self.last < 0.03:  # 上一个动作也由本跟踪器执行时，保留历史以平滑衔接
            self.action, self.hist = np.zeros(N), None

    def set_reference(self, ref, frame=0):
        """ref: 50Hz qpos 序列，处于世界坐标系。"""
        self.ref, self.frame = ref, frame
        diff = np.diff(ref[:, 7:], axis=0) * 50
        self.vel = np.vstack([diff, diff[-1:]])

    def __call__(self, data) -> np.ndarray:
        self.last = data.time
        quat = data.qpos[3:7].copy()
        now = (data.qvel[3:6].copy(), (data.qpos[7:7 + N] - self.DEFAULT)[LAB], data.qvel[6:6 + N][LAB],
               self.action.copy(), -rot(quat)[2])
        self.hist = [now] * 10 if self.hist is None else self.hist[1:] + [now]

        idx = np.minimum(self.frame + 5 * np.arange(10), len(self.ref) - 1)
        inv = quat * (1, -1, -1, -1)
        anchor = np.concatenate([rot(quat_mul(inv, self.ref[i, 3:7]))[:, :2].ravel() for i in idx])
        enc = np.zeros((1, 1762), np.float32)  # 模式 0（关节参考），未用到的输入保持为零
        q, dq = self.ref[idx, 7:], self.vel[idx].copy()
        if self.arm_weight > 0:
            q[:, 15:] += self.arm_weight * (self.arms - q[:, 15:])
            dq[:, 15:] *= 1 - self.arm_weight
        enc[0, 4:294] = q[:, LAB].ravel()
        enc[0, 294:584] = dq[:, LAB].ravel()
        enc[0, 601:661] = anchor
        token = self.encoder.run(None, {"obs_dict": enc})[0][0]
        obs = np.concatenate([token] + [np.concatenate([h[k] for h in self.hist]) for k in range(5)])
        self.action = self.decoder.run(None, {"obs_dict": obs[None].astype(np.float32)})[0][0].astype(float)
        self.frame = min(self.frame + 1, len(self.ref) - 1)
        target = np.zeros(N)
        target[LAB] = self.action
        return target * self.SCALE + self.DEFAULT


def load_clip(name: str) -> np.ndarray:
    """读取动作片段，返回 50Hz 的 qpos 序列。"""
    def csv(f):
        return np.loadtxt(CLIPS / name / f, delimiter=",", skiprows=1, ndmin=2)
    q = csv("joint_pos.csv")
    out = np.zeros((len(q), 36))
    out[:, :3], out[:, 3:7] = csv("body_pos.csv")[:, :3], csv("body_quat.csv")[:, :4]
    out[:, 7 + LAB] = q
    return out


# 模式名 -> (编号, 重新规划间隔秒)。静态模式只在指令变化时重新规划（间隔为 None）
MODES = {
    "idle": (0, None), "slow_walk": (1, 1.0), "walk": (2, 1.0), "run": (3, 0.12),
    "squat": (4, None), "kneel_two": (5, None), "kneel_one": (6, None), "lie_facedown": (7, None),
    "crawl": (8, 0.2), "boxing_idle": (9, None), "boxing_walk": (10, 1.0), "left_jab": (11, 1.0),
    "right_jab": (12, 1.0), "random_punches": (13, 1.0), "elbow_crawl": (14, 0.2), "left_hook": (15, 1.0),
    "right_hook": (16, 1.0), "happy": (17, 1.0), "stealth": (18, 1.0), "injured": (19, 1.0), "careful": (20, 1.0),
    "carrying": (21, 1.0), "crouch": (22, 1.0), "happy_dance": (23, 1.0), "zombie": (24, 1.0), "point": (25, 1.0),
    "scared": (26, 1.0)}
LOOKAHEAD = 6  # 规划提前量（50Hz 帧，120ms），需大于规划器推理时间
CROSSFADE = 8


class PlannedMotion:
    """由规划器实时驱动的动作。规划在后台线程进行，不阻塞仿真。"""
    KP, KD, DEFAULT = SonicTracker.KP, SonicTracker.KD, SonicTracker.DEFAULT
    done = False

    def __init__(self, tracker: SonicTracker, planner: Planner):
        self.tracker, self.planner = tracker, planner
        self.pool = ThreadPoolExecutor(1)
        self.command("idle")

    def command(self, mode, move=(0.0, 0.0), face=None, speed=-1.0, height=-1.0):
        """move、face 为世界坐标方向；face 为 None 时保持当前朝向。"""
        self.cmd = (mode, tuple(np.round(move, 3)), None if face is None else tuple(np.round(face, 3)),
                    round(float(speed), 2), round(float(height), 3))

    def start(self, data):
        self.t = 0.0
        qpos = data.qpos[:36].copy()
        a = 2 * np.arctan2(qpos[6], qpos[3])
        self.face = (float(np.cos(a)), float(np.sin(a)))
        self.pending, self.planned, self.age = None, None, 0.0
        self.tracker.start(data, self._plan(np.repeat(qpos[None], 4, axis=0), self.cmd))
        self.planned = self.cmd

    def _plan(self, context, cmd):
        mode, move, face, speed, height = cmd
        return self.planner(context, MODES[mode][0], move, face or self.face, speed, height)

    def _submit(self):
        ref, start = self.tracker.ref, self.tracker.frame + LOOKAHEAD
        t = np.minimum(start + np.arange(4) * 50 / 30, len(ref) - 1)
        i = t.astype(int)
        context = lerp_pose(ref[i], ref[np.minimum(i + 1, len(ref) - 1)], (t - i)[:, None])
        if self.cmd[2]:
            self.face = self.cmd[2]
        self.pending = (LOOKAHEAD, self.pool.submit(self._plan, context, self.cmd))
        self.planned, self.age = self.cmd, 0.0

    def _merge(self, new):
        """从当前帧起，用交叉淡化接上新的参考动作。"""
        old, f = self.tracker.ref, self.tracker.frame
        n = min(CROSSFADE, len(new))
        w = np.linspace(0, 1, n + 1)[1:, None]
        idx = np.minimum(f + np.arange(n), len(old) - 1)
        self.tracker.set_reference(np.vstack([lerp_pose(old[idx], new[:n], w), new[n:]]))

    def __call__(self, data) -> np.ndarray:
        interval = MODES[self.cmd[0]][1]
        if self.pending:
            left, future = self.pending
            if left <= 0:
                self.pending = None
                self._merge(future.result())  # 通常早已算完；超时则在此等待
            else:
                self.pending = (left - 1, future)
        elif self.cmd != self.planned or (interval and self.cmd[3] != 0 and self.age >= interval):
            self._submit()
        self.age += 0.02
        self.t += 0.02
        return self.tracker(data)


class ReferenceMotion:
    """跟踪一段固定的参考动作，由子类的 build() 生成。"""
    KP, KD, DEFAULT = SonicTracker.KP, SonicTracker.KD, SonicTracker.DEFAULT

    def __init__(self, tracker: SonicTracker):
        self.tracker = tracker

    def start(self, data):
        self.tracker.start(data, self.build(data.qpos[:36].copy()))
        self.t = 0.0

    @property
    def done(self) -> bool:
        return self.tracker.frame >= len(self.tracker.ref) - 1

    def __call__(self, data) -> np.ndarray:
        self.t += 0.02
        return self.tracker(data)


class ClipMotion(ReferenceMotion):
    """播放一段录制好的全身动作。"""
    LEAD_IN = 40  # 从当前姿态过渡到动作首帧的帧数

    def __init__(self, tracker: SonicTracker, name: str):
        super().__init__(tracker)
        self.clip = load_clip(name)

    @property
    def length(self) -> float:
        return (len(self.clip) + self.LEAD_IN) / 50

    def build(self, here):
        clip = self.clip.copy()
        turn = quat_mul(heading(here[3:7]), heading(clip[0, 3:7]) * (1, -1, -1, -1))
        clip[:, :3] = (clip[:, :3] - [*clip[0, :2], 0]) @ rot(turn).T + [*here[:2], 0]
        clip[:, 3:7] = [quat_mul(turn, q) for q in clip[:, 3:7]]
        w = np.linspace(0, 1, self.LEAD_IN)[:, None]
        lead = lerp_pose(np.repeat(here[None], self.LEAD_IN, 0), np.repeat(clip[:1], self.LEAD_IN, 0), w * w * (3 - 2 * w))
        return np.vstack([lead, clip])


# 俯卧时的关节角度（规划器 lie_facedown 模式的稳态）
_PRONE = np.array([-0.74, 0.75, 0.58, 1.72, -0.12, -0.08, 0.09, -0.13, -0.32, 0.19, -0.12, 0.06]
                  + [-0.25, -0.13, 0.01, -0.55, 0.8, -0.42, -0.66, 0.66, -0.28, 0.56]
                  + [-0.96, -1.09, -0.04, -0.54, -0.36, 0.04, 0.06])


class RollOver(ReferenceMotion):
    """从仰卧或侧卧翻成俯卧：绕身体长轴转动，同时外侧的腿和手臂跨过身体。"""
    SECONDS, OVERSHOOT, TUCK = 2.0, 1.2, 1.0

    def build(self, here):
        R = rot(here[3:7])
        angle = np.arctan2(-R[2, 1], -R[2, 0])  # 转过此角度后胸口朝下
        s = 1 if angle > 0 else -1  # 正数向左翻，由右侧手脚跨过去
        hip, shoulder = (6, 22) if s > 0 else (0, 15)
        other = 15 if s > 0 else 22
        mid = _PRONE.copy()
        mid[[hip, hip + 1, hip + 2, hip + 3]] = -self.TUCK, 0.4 * s, 0.6 * s, self.TUCK
        mid[12] = 0.8 * s  # 腰部扭转
        mid[[shoulder, shoulder + 1, shoulder + 3]] = -1.5, 0.4 * s, 1.2
        mid[[other, other + 3]] = -2.6, 1.3  # 下方手臂举过头顶，避免被压住
        n = int(self.SECONDS * 50)
        ref = np.repeat(here[None], n + 50, axis=0)
        for k, frame in enumerate(ref):
            w = min(1.0, k / n)
            a = angle * (w * w * (3 - 2 * w) * self.OVERSHOOT if w < 1 else 1.0)
            frame[2] = 0.2 + 0.05 * np.sin(np.pi * w)
            frame[3:7] = quat_mul(here[3:7], (np.cos(a / 2), 0, 0, np.sin(a / 2)))
            u, v = min(1.0, w / 0.35), max(0.0, (w - 0.65) / 0.35)
            frame[7:] = (1 - v) * ((1 - u) * here[7:] + u * mid) + v * _PRONE
        return ref
