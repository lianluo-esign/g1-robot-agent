"""迈步动作：用几个干脆的步子原地转身或挪到指定位置。

先规划每一步的落脚点，再由逆运动学生成全身参考动作，交给 SONIC 跟踪。
"""
from __future__ import annotations

import mujoco
import numpy as np

from .sonic import ReferenceMotion, lerp_pose

MAX_TURN = np.radians(50)    # 相邻两步之间身体最多转过的角度
MAX_STRIDE, MAX_BACK, MAX_SIDE = 0.28, 0.15, 0.12  # 相邻两步之间身体最多前进、后退、侧移的距离（米）
LEGS = (np.arange(0, 6), np.arange(6, 12))
WAIST_YAW, L_SHOULDER, R_SHOULDER = 12, 15, 22


# 左右对称的自然站姿：膝盖微屈，双臂下垂
STAND = np.concatenate([[-0.2, 0, 0, 0.42, -0.22, 0] * 2, [0, 0, 0],
                        [0.1, 0.2, 0, 0.9, 0, 0, 0], [0.1, -0.2, 0, 0.9, 0, 0, 0]])


def ease(w):
    w = np.clip(w, 0, 1)
    return w * w * w * (10 - 15 * w + 6 * w * w)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def step_count(turn, side) -> int:
    """side: 机体坐标系中的位移 (前, 左)。"""
    need = max(abs(turn) / MAX_TURN, side[0] / MAX_STRIDE, -side[0] / MAX_BACK, abs(side[1]) / MAX_SIDE)
    return 1 + max(1, int(np.ceil(need - 0.05)))


class StepMotion(ReferenceMotion):
    STEP_TIME, LIFT, SWING = 0.5, 0.1, 0.8  # 每步时长、抬脚高度、摆腿占比
    SWAY, EARLY, LEAD = 0.05, 3, 0.22        # 重心侧移、侧移提前的帧数、上身领先角度
    SOLE, MIN_KNEE = 0.034, 0.3  # 脚踝离地高度；膝盖至少保持的弯曲，避免腿拉直后动作突变

    def __init__(self, tracker, model):
        super().__init__(tracker)
        self.m, self.d = model, mujoco.MjData(model)
        self.stand = stand = np.concatenate([[0, 0, 0, 1, 0, 0, 0], STAND])
        self.feet = [model.body(f"{n}_ankle_roll_link").id for n in ("left", "right")]
        self.d.qpos[:36] = stand
        mujoco.mj_kinematics(model, self.d)
        stand[2] = self.SOLE - min(self.d.xpos[f][2] for f in self.feet)
        self.nominal = [self.d.xpos[f] + [0, 0, stand[2]] for f in self.feet]
        self.sole = [self.d.xmat[f].reshape(3, 3).copy() for f in self.feet]
        hips = [model.body(f"{n}_hip_pitch_link").id for n in ("left", "right")]
        self.hips = [self.d.xpos[h].copy() for h in hips]  # 相对骨盆
        self.d.qpos[7 + 3] = self.MIN_KNEE
        mujoco.mj_kinematics(model, self.d)
        self.reach = np.linalg.norm(self.d.xpos[self.feet[0]] - self.d.xpos[hips[0]])  # 腿能够到的最远距离
        self.ref = None

    def plan(self, here, x, y, turn):
        """here: 当前 qpos；x, y: 目标位置；turn: 转过的角度，可超过一圈。结果在 start() 时使用。"""
        m, d = self.m, self.d
        yaw0 = 2 * np.arctan2(here[6], here[3])
        delta = np.array([x, y]) - here[:2]
        d.qpos[:36] = here
        mujoco.mj_kinematics(m, d)
        ground = min(d.xpos[f][2] for f in self.feet) - self.nominal[0][2]
        foot = [np.array([*d.xpos[f][:2], yaw0 + wrap(np.arctan2(*d.xmat[f].reshape(3, 3)[[1, 0], 0]) - yaw0)])
                for f in self.feet]
        side = rz(yaw0)[:2, :2].T @ delta
        n = step_count(turn, side)
        # 先迈转向或移动方向一侧的脚，两脚不会互相绊到
        first = 0 if (turn if abs(turn) > 0.3 else side[1]) >= 0 else 1

        def body(f):  # 进度 f 处的身体位置和朝向
            return here[:2] + delta * f, yaw0 + turn * f
        per = int(self.STEP_TIME * 50)
        lead_in, settle = 12, 20
        total = lead_in + n * per + settle
        ref = np.repeat(self.stand[None], total, axis=0)
        # 重心移向支撑脚（左为正）：略早于抬脚开始，平滑过渡
        sway = np.zeros(total + 40)
        for i in range(n):
            a = 20 + lead_in + i * per - self.EARLY
            sway[a:a + per] = -1 if (first + i) % 2 == 0 else 1
        win = np.hanning(17)
        sway = self.SWAY * np.convolve(sway, win / win.sum(), "same")[20:-20]
        swing_dir = np.sign(turn) * min(1.0, abs(turn) / 1.0)
        plans = []
        for k in range(total):
            t = (k - lead_in) / per
            j = int(np.clip(np.floor(t), 0, n - 1))
            u = np.clip(t - j, 0, 1)                    # 当前这步的进度
            tgt = []
            for a in (0, 1):
                p, lift = foot[a].copy(), 0.0
                for i in range(j + 1):                  # 累加已完成的步子
                    if (first + i) % 2 != a:
                        continue
                    f = min(1.0, (i + 1) / (n - 1))
                    c, h = body(f)
                    land = np.array([*(c + (rz(h) @ self.nominal[a])[:2]), h])
                    w = ease((u - (1 - self.SWING) / 2) / self.SWING) if i == j else 1.0
                    if i == j and t >= 0:
                        lift = self.LIFT * np.sin(np.pi * w)
                    p = p + (land - p) * (w if t >= 0 else 0)
                tgt.append((p, lift))
            mid = (tgt[0][0] + tgt[1][0]) / 2
            stance = 1 - (first + j) % 2
            across = tgt[0][0][:2] - tgt[1][0][:2]
            across /= max(np.linalg.norm(across), 1e-6)
            q = ref[k]
            q[:2] = mid[:2] + across * sway[k] - (rz(mid[2]) @ ((self.nominal[0] + self.nominal[1]) / 2))[:2]
            q[2] += ground
            q[3:7] = np.cos(mid[2] / 2), 0, 0, np.sin(mid[2] / 2)
            # 上身略微领先转动，手臂随之自然摆动
            prog = np.clip((k - 2) / (lead_in + (n - 0.5) * per), 0, 1)
            env = np.sin(np.pi * prog)
            q[7 + WAIST_YAW] += self.LEAD * swing_dir * env
            sw = 0.18 * np.sin(np.pi * u) * (1 if stance else -1) if 0 <= t < n else 0.0
            q[7 + L_SHOULDER] += sw
            q[7 + R_SHOULDER] -= sw
            plans.append(tgt)
        # 步子较大、腿够不到落脚点时，平滑地降低骨盆
        drop = np.zeros(total)
        for k, tgt in enumerate(plans):
            for a in (0, 1):
                (px, py, _), lift = tgt[a]
                hip = ref[k, :3] + rz(2 * np.arctan2(ref[k, 6], ref[k, 3])) @ self.hips[a]
                flat = min(np.hypot(px - hip[0], py - hip[1]), 0.95 * self.reach)
                ankle = self.nominal[a][2] + ground + lift
                drop[k] = max(drop[k], hip[2] - ankle - np.sqrt(self.reach ** 2 - flat ** 2))
        wide = np.lib.stride_tricks.sliding_window_view(np.pad(drop, 12, mode="edge"), 25).max(axis=1)
        ref[:, 2] -= np.convolve(np.pad(wide, 8, mode="edge"), win / win.sum(), "same")[8:-8]
        leg = here[7:19].copy()
        for k, tgt in enumerate(plans):  # 腿部逆运动学，以上一帧为初值
            q = ref[k]
            d.qpos[:36] = q
            d.qpos[7:19] = leg
            for _ in range(8 if k == 0 else 3):
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                for a in (0, 1):
                    (px, py, h), lift = tgt[a]
                    J = np.zeros((6, m.nv))
                    mujoco.mj_jacBody(m, d, J[:3], J[3:], self.feet[a])
                    J = J[:, 6 + LEGS[a]]
                    E = rz(h) @ self.sole[a] @ d.xmat[self.feet[a]].reshape(3, 3).T
                    e = np.array([px, py, self.nominal[a][2] + ground + lift, 0, 0, 0])
                    e[:3] -= d.xpos[self.feet[a]]
                    e[3:] = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
                    d.qpos[7 + LEGS[a]] += np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), -0.3, 0.3)
                d.qpos[7:19] = np.clip(d.qpos[7:19], m.jnt_range[1:13, 0], m.jnt_range[1:13, 1])
            leg = q[7:19] = d.qpos[7:19].copy()
        w = ease(np.arange(lead_in) / lead_in)[:, None]
        ref[:lead_in] = lerp_pose(np.repeat(here[None], lead_in, 0), ref[:lead_in], w)
        self.ref = ref
        return ref

    def build(self, here):
        return self.ref
