"""神经网络动作策略（50Hz）。每个策略读取机器人状态，输出 29 个关节的目标角度和 PD 增益。

- BalancePolicy：NVIDIA GR00T-WholeBodyControl，控制腿和腰：站立、行走、下蹲、躯干倾斜；手臂另行控制。
- PhaseMotion / TrackedMotion：RoboMimic_Deploy 中的整套全身动作（舞蹈、功夫等）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

THIRD = Path(__file__).resolve().parent.parent / "third_party"
GROOT = THIRD / "GR00T-WholeBodyControl/decoupled_wbc/sim2mujoco/resources/robots/g1/policy"
MIMIC = THIRD / "RoboMimic_Deploy/policy"
N = 29
N_LOWER = 15  # 腿 12 + 腰 3

LEG_DEFAULT = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2)
STAND_HEIGHT = 0.74


def load(path: Path, threads=1) -> ort.InferenceSession:
    opt = ort.SessionOptions()
    opt.intra_op_num_threads, opt.inter_op_num_threads = threads, 1  # 小网络用多线程反而慢
    return ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])


def rot(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_rot(R) -> np.ndarray:
    a = np.arctan2(R[1, 0], R[0, 0])
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


class BalancePolicy:
    KP = np.array([150, 150, 150, 200, 40, 40] * 2 + [250] * 3, float)
    KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5] * 3, float)
    DEFAULT = np.concatenate([LEG_DEFAULT, np.zeros(3)])

    def __init__(self):
        self.balance = load(GROOT / "GR00T-WholeBodyControl-Balance.onnx")
        self.walk = load(GROOT / "GR00T-WholeBodyControl-Walk.onnx")
        self.reset()

    def reset(self):
        self.action = np.zeros(N_LOWER)
        self.history = np.zeros((6, 86), np.float32)

    def __call__(self, data, cmd, height, rpy) -> np.ndarray:
        """cmd: 机体系 (vx, vy, 角速度)；rpy: 躯干姿态。返回下半身 15 个关节的目标角度。"""
        q = data.qpos[7:7 + N].copy()
        q[:N_LOWER] -= self.DEFAULT
        obs = np.concatenate([np.asarray(cmd) * (2.0, 2.0, 0.5), [height], rpy, data.qvel[3:6] * 0.5,
                              -rot(data.qpos[3:7])[2], q, data.qvel[6:6 + N] * 0.05, self.action])
        self.history = np.roll(self.history, -1, axis=0)
        self.history[-1] = obs
        net = self.balance if np.linalg.norm(cmd) <= 0.05 else self.walk
        self.action = net.run(None, {"input": self.history.reshape(1, -1)})[0][0].astype(float)
        return self.action * 0.25 + self.DEFAULT


class PhaseMotion:
    """23 关节、以进度为输入的动作策略（手腕固定）。"""
    KP = np.array([100, 100, 100, 200, 20, 20] * 2 + [400] * 3 + [90, 60, 20, 60, 20, 20, 20] * 2, float)
    KD = np.array([2.5, 2.5, 2.5, 5, 0.2, 0.1] * 2 + [5] * 3 + [2, 1, 0.4, 1, 0.4, 0.4, 0.4] * 2, float)
    DEFAULT = np.concatenate([LEG_DEFAULT, np.zeros(17)])
    USED = np.r_[0:19, 22:26]

    def __init__(self, path: Path, length: float, play: float, history_first=False):
        """length: 动作完整时长；play: 实际播放到第几秒。"""
        self.net, self.length, self.play, self.history_first = load(path), length, play, history_first
        self.start(None)

    def start(self, data):
        self.t, self.action = 0.0, np.zeros(23)
        self.hist = {k: np.zeros((4, n)) for k, n in
                     (("action", 23), ("omega", 3), ("q", 23), ("dq", 23), ("grav", 3), ("phase", 1))}

    @property
    def done(self) -> bool:
        return self.t >= self.play

    def __call__(self, data) -> np.ndarray:
        now = {"action": self.action, "omega": data.qvel[3:6] * 0.25,
               "q": (data.qpos[7:7 + N] - self.DEFAULT)[self.USED], "dq": data.qvel[6:6 + N][self.USED] * 0.05,
               "grav": -rot(data.qpos[3:7])[2], "phase": np.array([min(self.t / self.length, 1.0)])}

        def push():
            for k, v in now.items():
                self.hist[k] = np.vstack([v, self.hist[k][:-1]])
        if self.history_first:  # 舞蹈策略的历史中包含当前帧
            push()
        past = np.concatenate([h.ravel() for h in self.hist.values()])
        if not self.history_first:
            push()
        obs = np.concatenate([now["action"], now["omega"], now["q"], now["dq"], past, now["grav"], now["phase"]])
        self.action = np.clip(self.net.run(None, {"actor_obs": obs[None].astype(np.float32)})[0][0], -10, 10).astype(float)
        self.t += 0.02
        target = self.DEFAULT.copy()
        target[self.USED] += self.action * 0.25
        return target


class TrackedMotion:
    """BeyondMimic 动作跟踪策略：参考动作存于 ONNX 模型内。"""

    def __init__(self, path: Path, joint_names: list[str], duration: float, torso_id: int):
        self.net, self.duration = load(path), duration
        meta = self.net.get_modelmeta().custom_metadata_map

        def nums(key):
            return np.array([float(x) for x in meta[key].split(",")])
        order = [joint_names.index(n) for n in meta["joint_names"].split(",")]
        self.order, self.default, self.scale = np.array(order), nums("default_joint_pos"), nums("action_scale")
        self.KP, self.KD, self.DEFAULT = np.zeros(N), np.zeros(N), np.zeros(N)
        self.KP[order], self.KD[order], self.DEFAULT[order] = nums("joint_stiffness"), nums("joint_damping"), self.default
        self.torso_ref = meta["body_names"].split(",").index("torso_link")
        self.torso_id = torso_id
        self.t = 0.0

    @property
    def done(self) -> bool:
        return self.t >= self.duration

    def _run(self, obs):
        step = np.array([[round(self.t / 0.02)]], np.float32)
        out = self.net.run(None, {"obs": obs[None].astype(np.float32), "time_step": step})
        self.ref_q, self.ref_dq = out[1][0], out[2][0]
        self.ref_R = rot(out[4][0, self.torso_ref])
        return out[0][0].astype(float)

    def start(self, data):
        self.t = 0.0
        self._run(np.zeros(154))
        self.action = np.zeros(N)
        self.align = yaw_rot(data.xmat[self.torso_id].reshape(3, 3)) @ yaw_rot(self.ref_R).T

    def __call__(self, data) -> np.ndarray:
        R = data.xmat[self.torso_id].reshape(3, 3)
        rel = R.T @ self.align @ self.ref_R
        obs = np.concatenate([self.ref_q, self.ref_dq, rel[:, :2].ravel(), data.qvel[3:6],
                              data.qpos[7:7 + N][self.order] - self.default, data.qvel[6:6 + N][self.order], self.action])
        self.action = self._run(obs)
        self.t += 0.02
        target = np.zeros(N)
        target[self.order] = self.action * self.scale + self.default
        return target
