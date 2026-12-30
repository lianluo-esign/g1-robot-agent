"""G1 人形机器人仿真：场景、500Hz 关节 PD 控制、50Hz 动作策略切换。

本模块不含线程，也不含大模型；step() 每次推进一个物理步（2ms）。
"""
from __future__ import annotations

import mujoco
import numpy as np

from .enemy import Enemy
from .evasion import Thrusters
from .skins import apply_skin
from .whole_body import N, N_LOWER, STAND_HEIGHT, THIRD, BalancePolicy, rot
from .world import World

ROBOT_XML = THIRD / "unitree_rl_gym/resources/robots/g1_description/g1_29dof_rev_1_0.xml"

DT = 0.002
DECIMATION = 10  # 策略 50Hz
MOTION_BLEND = 0.2  # 切入整套动作时的过渡时间（秒），实测此值成功率最高

# 双臂各 7 个关节：肩俯仰、肩侧展、肩旋转、肘、腕旋转、腕俯仰、腕偏转
ARM_KP = np.full(14, 100.0)
ARM_KD = np.array([2, 2, 2, 2, 1, 0.5, 0.5] * 2)
ARM_DEFAULT = np.array([-0.016, 0.2, 0, 0.9, 0, 0, 0] + [-0.016, -0.2, 0, 0.9, 0, 0, 0])

def build_model(scene: str, skin: str) -> tuple[mujoco.MjModel, World]:
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    apply_skin(spec, skin)
    spec.option.timestep = DT
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    world = World(scene, spec)
    # 头部相机：朝机器人前方（+x），略向下看。列向量依次为相机的右、上、后方向
    p = np.deg2rad(15)
    R = np.array([[0, np.sin(p), -np.cos(p)], [-1, 0, 0], [0, np.cos(p), np.sin(p)]])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    spec.body("torso_link").add_camera(name="head", pos=(0.12, 0, 0.45), quat=quat, fovy=75)
    model = spec.compile()
    # 该模型未设置电机惯量和摩擦，补上策略训练时所用的值
    model.dof_armature[6:] = 0.01
    model.dof_frictionloss[6:] = 0.1
    return model, world


class G1Sim:
    def __init__(self, scene="basic", skin="default"):
        self.model, self.world = build_model(scene, skin)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.world.scan(self.model, self.data)
        self.joint_names = [self.model.actuator(i).name for i in range(N)]
        self.arm_names = [n.removesuffix("_joint") for n in self.joint_names[N_LOWER:]]
        self.arm_range = self.model.jnt_range[1 + N_LOWER:].copy()
        self.balance = BalancePolicy()
        self.thrusters = Thrusters(self.model)
        self.enemy = Enemy(self) if scene == "arena" else None
        self.kp0 = np.concatenate([BalancePolicy.KP, ARM_KP])
        self.kd0 = np.concatenate([BalancePolicy.KD, ARM_KD])
        self.reset()

    def reset(self):
        self.thrusters.off(self.data)
        mujoco.mj_resetData(self.model, self.data)
        if self.enemy:
            self.enemy.reset()
        self.data.qpos[2] = 0.78
        self.data.qpos[7:7 + N_LOWER] = BalancePolicy.DEFAULT
        self.data.qpos[7 + N_LOWER:] = ARM_DEFAULT
        self.cmd = np.zeros(3)  # vx, vy, 角速度（机体坐标系）
        self.height = STAND_HEIGHT
        self.torso = np.zeros(3)  # 躯干侧倾、前倾、扭转（弧度）
        self.arm_target = ARM_DEFAULT.copy()
        self.target = self.data.qpos[7:].copy()
        self.kp, self.kd = self.kp0, self.kd0
        self.motion = None
        self.limp = False  # 摔倒后关节只保留阻尼，避免挣扎
        self.counter = 0
        self.balance.reset()
        mujoco.mj_forward(self.model, self.data)

    # ---- 状态 ----
    @property
    def time(self) -> float:
        return self.data.time

    @property
    def pos(self) -> np.ndarray:
        return self.data.qpos[:3].copy()

    @property
    def altitude(self) -> float:
        """骨盆离脚下地面的高度。"""
        return float(self.data.qpos[2] - self.world.height(*self.data.qpos[:2]))

    @property
    def yaw(self) -> float:
        """朝向。俯身超过约 50° 时（爬行、趴下）改用头顶所指方向。"""
        R = rot(self.data.qpos[3:7])
        axis = 0 if R[2, 2] > 0.65 or R[2, 0] > 0 else 2
        return float(np.arctan2(R[1, axis], R[0, axis]))

    @property
    def fallen(self) -> bool:
        """姿态是否已失控。跟踪全身动作时，与参考姿态比较（爬行、趴下不算摔倒）。"""
        R = rot(self.data.qpos[3:7])
        tracker = getattr(self.motion, "tracker", None)
        if tracker is not None:
            ref = tracker.ref[tracker.frame]
            return bool(R[:, 2] @ rot(ref[3:7])[:, 2] < 0.3 or ref[2] - self.altitude > 0.4)
        return bool(self.altitude < 0.17 or R[2, 2] < 0.3)

    @property
    def upright(self) -> bool:
        return bool(self.altitude > 0.66 and rot(self.data.qpos[3:7])[2, 2] > 0.94)

    # ---- 控制 ----
    def start_motion(self, motion):
        """motion 须提供 start(data)、__call__(data)、done、t 和 KP/KD。"""
        motion.start(self.data)
        self.motion, self._from = motion, self.data.qpos[7:].copy() if self.limp else self.target.copy()
        self.limp = False

    def stop_motion(self):
        """切回平衡策略。手臂从当前角度出发，由控制层平滑收回。"""
        self.motion = None
        self.arm_target = self.data.qpos[7 + N_LOWER:].copy()
        self.balance.reset()

    def _control(self):
        if self.motion is not None and self.motion.done:
            self.stop_motion()
        if self.motion is not None:
            w = min(1.0, self.motion.t / MOTION_BLEND)
            self.target = w * self.motion(self.data) + (1 - w) * self._from
            self.kp = w * self.motion.KP + (1 - w) * self.kp0
            self.kd = w * self.motion.KD + (1 - w) * self.kd0
        else:
            lower = self.balance(self.data, self.cmd, self.height, self.torso)
            self.target = np.concatenate([lower, self.arm_target])
            self.kp, self.kd = self.kp0, self.kd0

    def step(self):
        d = self.data
        if self.limp:
            d.ctrl[:] = -4.0 * d.qvel[6:]
        else:
            if self.counter % DECIMATION == 0:
                self._control()
            d.ctrl[:] = (self.target - d.qpos[7:]) * self.kp - d.qvel[6:] * self.kd
            if self.motion is None:
                d.ctrl[N_LOWER:] += d.qfrc_bias[6 + N_LOWER:]  # 手臂重力补偿
        d.xfrc_applied[self.thrusters.body] = 0
        self.thrusters.step(d)
        if self.enemy:
            self.enemy.step()
        mujoco.mj_step(self.model, d)
        self.counter += 1
