"""机器人外壳：只添加无质量、不参与碰撞的外观部件，不影响任何动作。

坐标为零位姿态下的世界坐标（x 向前，y 向左，z 向上，单位米）；y 不为零的部件自动左右对称。
要自定义造型，照着 MECHA 增改条目，再登记到 SKINS 即可。
"""
from __future__ import annotations

import mujoco
import numpy as np

B, C, E = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_ELLIPSOID
FRAME, WHITE, ORANGE, NAVY, GLOW, GOLD = ((0.16, 0.17, 0.2, 1), (0.88, 0.89, 0.92, 1), (0.95, 0.35, 0.08, 1),
                                          (0.1, 0.16, 0.38, 1), (0.2, 0.95, 1.0, 1), (0.98, 0.78, 0.2, 1))

# (所属部位, 形状, 位置, 半尺寸, 旋转角度 (绕x, 绕y, 绕z), 颜色)。"*" 代表 left / right
MECHA = [
    # 胸甲、进气口、能量核心
    ("torso_link", B, (0.085, 0.062, 1.06), (0.035, 0.055, 0.06), (0, 12, 18), NAVY),
    ("torso_link", B, (0.115, 0.065, 1.075), (0.012, 0.035, 0.022), (0, 12, 18), GOLD),
    ("torso_link", B, (0.09, 0, 1.0), (0.035, 0.03, 0.075), (0, -8, 0), WHITE),
    ("torso_link", C, (0.125, 0, 1.03), (0.02, 0.008, 0), (0, 90, 0), GLOW),
    ("torso_link", B, (0.075, 0, 0.9), (0.03, 0.05, 0.03), (0, -15, 0), ORANGE),
    ("torso_link", B, (0.0, 0.085, 1.135), (0.07, 0.035, 0.018), (12, 0, 0), WHITE),
    # 背包、推进器、背翼
    ("torso_link", B, (-0.115, 0, 1.04), (0.045, 0.085, 0.09), (0, 0, 0), WHITE),
    ("torso_link", C, (-0.13, 0.055, 0.935), (0.032, 0.03, 0), (0, 15, 0), FRAME),
    ("torso_link", C, (-0.138, 0.055, 0.905), (0.022, 0.006, 0), (0, 15, 0), GLOW),
    ("torso_link", B, (-0.17, 0.13, 1.17), (0.012, 0.035, 0.16), (-35, -20, 0), ORANGE),
    ("torso_link", B, (-0.17, 0.115, 1.05), (0.01, 0.028, 0.11), (-65, -20, 0), WHITE),
    # 头盔、面甲、V 形天线
    ("torso_link", B, (-0.02, 0, 1.3), (0.075, 0.066, 0.045), (0, 0, 0), WHITE),
    ("torso_link", B, (0.0, 0.078, 1.235), (0.045, 0.012, 0.055), (0, 0, 0), NAVY),
    ("torso_link", B, (0.082, 0.026, 1.262), (0.006, 0.022, 0.007), (12, 0, 0), GLOW),
    ("torso_link", B, (0.07, 0, 1.18), (0.02, 0.03, 0.028), (0, -20, 0), ORANGE),
    ("torso_link", B, (0.06, 0.06, 1.385), (0.005, 0.075, 0.009), (42, 0, 0), GOLD),
    ("torso_link", B, (0.058, 0, 1.335), (0.012, 0.014, 0.018), (0, 0, 0), ORANGE),
    # 肩甲
    ("*_shoulder_roll_link", B, (0.0, 0.205, 1.1), (0.075, 0.045, 0.062), (-14, 0, 0), WHITE),
    ("*_shoulder_roll_link", B, (0.0, 0.225, 1.165), (0.082, 0.05, 0.012), (-14, 0, 0), ORANGE),
    ("*_shoulder_roll_link", B, (0.0, 0.254, 1.09), (0.045, 0.006, 0.03), (-14, 0, 0), NAVY),
    # 前臂护甲
    ("*_elbow_link", B, (0.07, 0.205, 0.895), (0.07, 0.014, 0.042), (0, 0, 0), WHITE),
    ("*_elbow_link", B, (0.075, 0.222, 0.895), (0.05, 0.006, 0.018), (0, 0, 0), ORANGE),
    # 裙甲
    ("pelvis", B, (0.085, 0.055, 0.745), (0.012, 0.045, 0.06), (0, -12, 0), WHITE),
    ("pelvis", B, (0.08, 0, 0.76), (0.02, 0.018, 0.045), (0, 0, 0), ORANGE),
    # 大腿、膝、小腿、脚
    ("*_hip_yaw_link", B, (0.085, 0.118, 0.47), (0.022, 0.05, 0.085), (0, 10, 0), WHITE),
    ("*_knee_link", B, (0.075, 0.119, 0.345), (0.022, 0.042, 0.042), (0, 0, 0), ORANGE),
    ("*_knee_link", B, (0.06, 0.119, 0.2), (0.03, 0.055, 0.1), (0, -5, 0), WHITE),
    ("*_knee_link", B, (-0.07, 0.119, 0.22), (0.03, 0.045, 0.08), (0, 8, 0), NAVY),
    ("*_knee_link", C, (-0.105, 0.119, 0.16), (0.02, 0.025, 0), (0, 20, 0), GLOW),
    ("*_ankle_roll_link", B, (0.06, 0.119, 0.045), (0.075, 0.042, 0.016), (0, 8, 0), NAVY),
]
# 喷射推进器：喷口，以及平时透明、喷射时点亮的喷焰（名称见 evasion.FLAMES）。所有外观都有
FLAME = (0.35, 0.85, 1.0, 0.0)
NOZZLES = [
    ("torso_link", B, (-0.15, 0.115, 0.97), (0.035, 0.03, 0.04), (0, 0, 0), FRAME),
    ("torso_link", C, (-0.15, 0.15, 0.97), (0.028, 0.01, 0), (90, 0, 0), ORANGE),
]
JETS = [
    ("left", (-0.15, 0.31, 0.97), (0.03, 0.15, 0.03)), ("right", (-0.15, -0.31, 0.97), (0.03, 0.15, 0.03)),
    ("back", (-0.33, 0, 1.0), (0.17, 0.05, 0.04)), ("front", (0.28, 0, 1.03), (0.13, 0.025, 0.025)),
    ("down", (-0.14, 0, 0.75), (0.035, 0.07, 0.17)),
]
SKINS = {"default": None, "mecha": (FRAME, MECHA)}


def _euler(deg):
    x, y, z = np.radians(deg)
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def apply_skin(spec, name: str):
    """须在添加场景之前调用。"""
    base, parts = SKINS[name] or (None, [])
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = 0, 0, 0.793, 1, 0, 0, 0
    mujoco.mj_forward(model, data)
    if base:
        for body in spec.bodies:
            if body.name != "world":
                for g in body.geoms:
                    g.rgba = base

    def attach(body, shape, pos, size, R, color, label=""):
        i = model.body(body).id
        Rb = data.xmat[i].reshape(3, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (Rb.T @ R).ravel())
        g = spec.body(body).add_geom(type=shape, pos=Rb.T @ (np.array(pos) - data.xpos[i]), quat=quat, size=size,
                                     rgba=color, contype=0, conaffinity=0, mass=0, group=1)
        if label:
            g.name = label

    for where, shape, pos, size, angles, color in parts + NOZZLES:
        for s in ((1, -1) if pos[1] else (1,)):
            attach(where.replace("*", "left" if s > 0 else "right"), shape, np.array(pos) * (1, s, 1), size,
                   _euler((angles[0] * s, angles[1], angles[2] * s)), color)
    for label, pos, size in JETS:
        attach("torso_link", E, pos, size, np.eye(3), FLAME, f"flame_{label}")
