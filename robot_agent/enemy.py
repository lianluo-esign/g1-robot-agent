"""敌方炮塔（arena 场景）和自动闪避反射。

大模型决策需要几秒，来不及躲攻击，所以反射在 50Hz 控制循环里直接判断并触发闪避动作。
弹体按直线匀速飞行，每个物理步推进；是否命中由弹体与机器人碰撞外形的真实距离判定，命中会产生冲击。
"""
from __future__ import annotations

import mujoco
import numpy as np

# 攻击方式 -> (说明, 速度 米/秒, 弹体中心高度, 名称对应的几何体, 应对动作, 提前多久触发（秒）)
ATTACKS = {
    "shot": ("瞄准胸口的能量弹，用侧闪躲", 9.0, 1.0, "dodge", 0.42),
    "sweep": ("贴地横扫的光刃，用跳跃躲", 5.0, 0.12, "jump", 0.6),
    "slash": ("齐胸高的横向光刃，用滑铲躲", 5.0, 1.12, "slide", 0.62),
}
MUZZLE = np.array([7.0, 0.0])
PARKED = np.array([0, 0, -5.0])
IMPULSE = 18.0  # 命中的冲量（牛·秒）


def add_projectiles(spec):
    """弹体是运动学物体，不增加自由度，也不参与碰撞求解。"""
    ball, blade = mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE
    for name, shape, size, color in (("shot", ball, (0.1, 0, 0), (1, 0.25, 0.1, 1)),
                                     ("sweep", blade, (0.05, 1.6, 0), (1, 0.15, 0.6, 0.9)),
                                     ("slash", blade, (0.05, 1.6, 0), (1, 0.6, 0.1, 0.9))):
        body = spec.worldbody.add_body(name=f"attack_{name}", mocap=True, pos=PARKED)
        quat = (1, 0, 0, 0) if shape == ball else (np.sqrt(0.5), np.sqrt(0.5), 0, 0)  # 光刃横放
        body.add_geom(name=f"attack_{name}", type=shape, size=size, rgba=color, quat=quat, contype=0, conaffinity=0, group=1)


class Enemy:
    def __init__(self, sim):
        self.sim, m = sim, sim.model
        self.geom = {k: m.geom(f"attack_{k}").id for k in ATTACKS}
        self.mocap = {k: int(m.body(f"attack_{k}").mocapid[0]) for k in ATTACKS}
        root = m.body("pelvis").id
        self.hull = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body_rootid[m.geom_bodyid[g]] == root]
        self.torso = m.body("torso_link").id
        self.auto = True
        self.reset()

    def reset(self):
        self.kind, self.impact = None, 0.0
        self.log: list[dict] = []
        self.sim.data.mocap_pos[:] = PARKED

    def fire(self, kind: str):
        """朝机器人当前位置开火；一次只有一发。"""
        d, goal = self.sim.data, self.sim.pos[:2]
        _, speed, height, _, _ = ATTACKS[kind]
        self.dir = (goal - MUZZLE) / max(np.linalg.norm(goal - MUZZLE), 1e-6)
        self.vel = np.array([*self.dir * speed, 0.0])
        self.pos = np.array([*(MUZZLE + self.dir * 0.6), height])
        self.end = d.time + (np.linalg.norm(goal - MUZZLE) + 3.0) / speed
        a = np.arctan2(self.dir[1], self.dir[0]) / 2
        d.mocap_quat[self.mocap[kind]] = np.cos(a), 0, 0, np.sin(a)
        self.kind = kind
        self.log.append({"kind": kind, "hit": None, "gap": np.inf, "evaded": None})

    def threat(self):
        """需要立刻闪避时返回 (动作, 弹道相对机器人的横向偏移)，否则返回 None。"""
        if not self.auto or self.kind is None or self.log[-1]["evaded"]:
            return None
        _, speed, _, move, lead = ATTACKS[self.kind]
        rel = self.sim.pos[:2] - self.pos[:2]
        ahead = float(rel @ self.dir)
        side = float(self.dir[0] * rel[1] - self.dir[1] * rel[0])  # 机器人在弹道左侧为正
        v = self.sim.data.qvel[:2]  # 计入自身移动，预测弹体到达时的偏移
        eta = ahead / max(speed - float(v @ self.dir), 1.0)
        later = side + float(self.dir[0] * v[1] - self.dir[1] * v[0]) * eta
        if ahead < 0 or eta > lead or min(abs(side), abs(later)) > (0.6 if self.kind == "shot" else 2.0):
            return None
        return move, later

    def step(self):
        """每个物理步调用一次。"""
        d = self.sim.data
        if d.time < self.impact:
            d.xfrc_applied[self.torso, :3] += self.push
        if self.kind is None:
            return
        self.pos = self.pos + self.vel * self.sim.model.opt.timestep
        d.mocap_pos[self.mocap[self.kind]] = self.pos
        shot = self.log[-1]
        near = np.linalg.norm(self.pos[:2] - self.sim.pos[:2]) < 1.5 or self.kind != "shot"
        if near and self.sim.counter % 2 == 0:
            gap = min(mujoco.mj_geomDistance(self.sim.model, d, self.geom[self.kind], g, 1.0, None) for g in self.hull)
            shot["gap"] = min(shot["gap"], float(gap))
            if gap <= 0:
                shot["hit"] = True
                self.push, self.impact = self.vel / np.linalg.norm(self.vel) * IMPULSE / 0.05, d.time + 0.05
                return self._park()
        if d.time > self.end:
            shot["hit"] = False
            self._park()

    def _park(self):
        self.sim.data.mocap_pos[self.mocap[self.kind]] = PARKED
        self.kind = None
