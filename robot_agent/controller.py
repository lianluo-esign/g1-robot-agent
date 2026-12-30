"""技能层：在 G1Sim 之上以 50Hz 运行，把目标（走到某点、蹲下、手到某处）变成底层指令。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from .sim import ARM_DEFAULT, DECIMATION, DT, G1Sim
from . import evasion
from .footsteps import StepMotion
from .sonic import ClipMotion, PlannedMotion, Planner, RollOver, SonicTracker
from .whole_body import MIMIC, N_LOWER, STAND_HEIGHT, PhaseMotion, TrackedMotion, rot
from .world import Follower

CTRL_DT = DT * DECIMATION
JOINT_SPEED = 2.5   # rad/s，手臂关节的最大目标速度
HEIGHT_SPEED = 0.35  # m/s，下蹲、起身
TORSO_SPEED = 1.0   # rad/s
MIN_HEIGHT, MAX_LEAN = 0.25, np.array([0.5, 1.2, 1.2])
# 走路的实际速度 -> 规划器速度指令（实测）
WALK_SPEED, WALK_INPUT = (0.06, 0.21, 0.29, 0.56, 0.7, 0.86, 0.98, 1.1), (0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4)
ARM = {"left": slice(0, 7), "right": slice(7, 14)}

# 整套动作：名称 -> (说明, 播放秒数)。武术动作在结尾处策略会失稳，因此提前结束
MIMIC_MOTIONS = {
    "dance": ("查尔斯顿舞，约 18 秒，需要周围 1 米空地", 18.0),
    "kungfu": ("武术套路，约 14 秒，需要周围 1.5 米空地", 14.0),
    "kungfu_fast": ("另一段武术动作，约 8 秒，需要周围 3 米空地", 8.0),
    "kick": ("踢腿，约 4 秒，需要周围 1 米空地", 3.633),
    "fight": ("连续格斗动作，约 7 秒，需要周围 4 米空地", 7.4),
}
# SONIC 跟踪的动作片段：名称 -> (说明, 片段目录)
CLIP_MOTIONS = {
    "macarena": ("玛卡雷娜舞，带跳跃，约 28 秒，需要周围 1 米空地", "macarena_001__A545"),
    "party_dance": ("派对舞，约 11 秒，需要周围 1.5 米空地", "dance_in_da_party_001__A464"),
    "front_kick": ("单次正踢，约 5 秒，需要周围 1.5 米空地", "neutral_kick_R_001__A543"),
    "lunge": ("弓步，约 10 秒，需要周围 1.5 米空地", "forward_lunge_R_001__A359_M"),
    "deep_squat": ("标准深蹲，约 10 秒", "squat_001__A359"),
    "one_leg_hop": ("单腿跳，约 12 秒，需要周围 2 米空地", "tired_one_leg_jumping_R_001__A359"),
    "spin_walk": ("边走边转身一圈，约 11 秒，需要前方 6 米空地", "walking_quip_360_R_002__A428"),
}
MOTIONS = {k: v[0] for k, v in (MIMIC_MOTIONS | CLIP_MOTIONS).items()}

# 移动风格：名称 -> (说明, 默认速度, 最低, 最高)；速度为 None 时由风格决定
STYLES = {
    "run": ("跑步", 2.0, 1.5, 3.0), "crawl": ("手膝爬行", 0.7, 0.4, 1.0), "elbow_crawl": ("匍匐前进", 0.8, 0.7, 1.0),
    "crouch": ("猫腰走", None, 0, 0), "stealth": ("潜行", None, 0, 0), "careful": ("小心翼翼", None, 0, 0),
    "injured": ("跛行", None, 0, 0), "zombie": ("僵尸步", None, 0, 0), "scared": ("害怕", None, 0, 0),
    "happy": ("欢快", None, 0, 0), "happy_dance": ("边跳舞边前进", None, 0, 0), "carrying": ("双手前伸搬东西", None, 0, 0),
    "point": ("用手指着走", None, 0, 0), "boxing_walk": ("拳击步", 0.8, 0.7, 1.5),
}
POSES = {"kneel_one": ("单膝跪地", 0.3), "kneel_two": ("双膝跪地", 0.3), "lie_facedown": ("趴在地上", 0.2),
         "boxing_idle": ("拳击预备姿势", -1.0)}
EVASIONS = {"dodge": "推进器喷射侧闪，约 1.1 米，0.25 秒内离开原位", "jump": "双腿起跳，双脚离地约 0.5 米",
            "slide": "滑铲，贴地滑行，共前进约 3 米（最多 3.6 米），可从约 0.9 米高的光刃下穿过"}
PUNCHES = {"left_jab": "左直拳", "right_jab": "右直拳", "left_hook": "左勾拳", "right_hook": "右勾拳",
           "random_punches": "随机组合拳"}


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class NoRoute(Exception):
    """没有可通行的路线。"""


class Controller:
    def __init__(self, sim: G1Sim):
        self.sim = sim
        m = sim.model
        self.hand = {s: m.body(f"{s}_wrist_yaw_link").id for s in ARM}
        self.hand_offset = np.array([0.10, 0.0, 0.0])  # 手掌中心相对腕部
        self._motions: dict = {}
        self.tracker = SonicTracker()
        self.planned = PlannedMotion(self.tracker, Planner())
        self.steps = StepMotion(self.tracker, m)
        self.pool = ThreadPoolExecutor(1)
        self.trip = None  # 最近一次 goto 的参数，闪避后据此继续
        self.reset()

    def reset(self):
        self.sim.reset()
        self.arm_goal = ARM_DEFAULT.copy()
        self.height_goal = STAND_HEIGHT
        self.torso_goal = np.zeros(3)
        self.reach: dict[str, np.ndarray] = {}  # 手 -> 世界坐标目标
        self.script = None  # 多阶段动作（生成器），运行期间接管控制
        self.pose = None    # 正在保持的 SONIC 姿势
        self.fallen = False
        self.lost_time = 0.0
        self.rising = False     # 正在为行走而站直
        self.free_arms = False  # 全身动作期间手臂仍可单独控制
        self.hold()

    # ---- 目标设定（以下仅在站立平衡时使用） ----
    def hold(self):
        """在当前位置站住。"""
        self.mode, self.target = "hold", np.array([*self.sim.pos[:2], self.sim.yaw])

    def route(self, x, y, margins=(0.0,)) -> np.ndarray:
        """规划路线；目标被占用时终点为旁边最近的可站立位置。依次尝试各档额外避让距离。"""
        for margin in margins:
            path, short = self.sim.world.plan(self.sim.pos[:2], (x, y), margin)
            if short < 0.05:
                break
        if short > 1.3:
            raise NoRoute(f"没有能走到 ({x:.1f}, {y:.1f}) 的路线，最近只能到 ({path[-1][0]:.1f}, {path[-1][1]:.1f})，"
                          f"距目标 {short:.1f} 米")
        return path

    def goto(self, x, y, yaw=None, speed=0.7, style="normal"):
        """沿规划的路线走到目标。normal 步态下手臂可单独控制。"""
        # 跑步转弯半径大，多留余量
        path = self.route(x, y, (0.3, 0.14, 0.0) if style == "run" else (0.14, 0.0))
        self._run(self._travel(path, style, speed, yaw), free_arms=style == "normal")
        self.trip = (x, y, yaw, speed, style)

    def turn_by(self, angle: float):
        """原地转过 angle 弧度，可超过一圈。"""
        self._run(self._turn(angle), free_arms=True)

    def square_up(self):
        """原地迈两步，把双脚摆正。"""
        self._run(self._turn(0.0, force=True), free_arms=True)

    def velocity(self, vx, vy, wz):
        self._run(self._cruise(*np.clip([vx, vy, wz], [-0.8, -0.8, -1.2], [1.1, 0.8, 1.2])), free_arms=True)

    def set_arms(self, targets: dict[str, float]):
        """targets: 关节名 -> 弧度，截断到关节限位以内。"""
        for name, value in targets.items():
            i = self.sim.arm_names.index(name)
            lo, hi = self.sim.arm_range[i]
            self.arm_goal[i] = np.clip(value, lo + 0.05, hi - 0.05)
            self.reach.pop("left" if i < 7 else "right", None)

    def set_posture(self, height=None, lean=None):
        """height: 骨盆高度（米）；lean: 躯干（侧倾, 前倾, 扭转），None 表示不变。"""
        if height is not None:
            self.height_goal = float(np.clip(height, MIN_HEIGHT, STAND_HEIGHT))
        for i, v in enumerate(lean or ()):
            if v is not None:
                self.torso_goal[i] = np.clip(v, -MAX_LEAN[i] if i != 1 else -0.3, MAX_LEAN[i])

    def reach_to(self, side: str, point):
        self.reach[side] = np.asarray(point, float)

    def relax(self):
        self.reach.clear()
        self.arm_goal[:] = ARM_DEFAULT

    def stand_neutral(self):
        self.relax()
        self.set_posture(STAND_HEIGHT, (0, 0, 0))

    def play(self, name: str):
        """播放整套动作。须先处于自然站立姿态。"""
        if name not in self._motions:
            t = MIMIC_MOTIONS.get(name, (None, None))[1]
            self._motions[name] = {
                "dance": lambda: PhaseMotion(MIMIC / "dance/model/dance_0605.onnx", 18.0, t, history_first=True),
                "kungfu": lambda: PhaseMotion(MIMIC / "kungfu/model/kungfu_0609.onnx", 17.433, t),
                "kungfu_fast": lambda: PhaseMotion(MIMIC / "kungfu2/model/kungfu2_0609.onnx", 18.4, t),
                "kick": lambda: PhaseMotion(MIMIC / "kick/model/kick_0607.onnx", 3.633, t),
                "fight": lambda: TrackedMotion(MIMIC / "beyond_mimic/model/policy_fightAndSports1_s1.onnx",
                                               self.sim.joint_names, t, self.sim.model.body("torso_link").id),
            }.get(name, lambda: ClipMotion(self.tracker, CLIP_MOTIONS[name][1]))()
        self.sim.start_motion(self._motions[name])
        self.mode = "motion"

    def stop(self):
        """中断一切动作，恢复站立。"""
        if self.fallen:
            return
        if self.sim.motion is not None or self.script is not None:
            self._run(self._stand(neutral=not self.free_arms), free_arms=self.free_arms)
        else:
            self.hold()

    # ---- 全身动作（走、跑、爬、跪、拳击、起身），以生成器分阶段执行 ----
    def _run(self, script, free_arms=False):
        self.script, self.mode, self.pose = script, "script", None
        self.free_arms, self.rising = free_arms, False

    def take_pose(self, name: str):
        self._run(self._take_pose(name))

    def punch(self, name: str, seconds: float):
        self._run(self._punch(name, seconds))

    # 可被闪避打断的阶段；爬起、表演等过程中不闪避
    INTERRUPTIBLE = ("_travel", "_cruise", "_stand", "_turn", "_correct")

    @property
    def can_evade(self) -> bool:
        if self.fallen or not self.sim.upright:
            return False
        return self.mode == "hold" if self.script is None else self.script.gi_code.co_name in self.INTERRUPTIBLE

    def evade(self, kind: str, forward=0.0, left=0.0):
        """立即闪避。行走途中触发时，闪避后继续走向原目标。"""
        walking = self.script is not None and self.script.gi_code.co_name == "_travel"
        self._run(self._evade(kind, forward, left, self.trip if walking else None))

    def room(self, forward, left, limit) -> float:
        """沿机体方向可安全移动的距离，不超过 limit。"""
        c, s = np.cos(self.sim.yaw), np.sin(self.sim.yaw)
        d, w = np.array([c * forward - s * left, s * forward + c * left]), self.sim.world
        for r in np.arange(0.2, limit + 0.3, 0.1):
            if w.dist[w.cell(self.sim.pos[:2] + d * r)] < w.BODY:
                return max(0.0, r - 0.4)
        return limit

    def _evade(self, kind, forward, left, trip):
        s, jets = self.sim, self.sim.thrusters
        if kind == "jump":
            v = s.data.qvel[:2].copy()
            motion = (evasion.jump(self.tracker) if np.linalg.norm(v) < 0.3 else
                      evasion.boost_jump(self.tracker, jets, v * 0.3))
        elif kind == "slide":
            full = evasion.SLIDE[0]
            motion = evasion.slide(self.tracker, jets, s.yaw, [max(0.0, self.room(1, 0, full + 0.8) - 0.8), *evasion.SLIDE[1:]])
        else:
            p = evasion.DODGE
            motion = evasion.dodge(self.tracker, jets, forward, left, s.yaw,
                                   p | {"dist": self.room(forward, left, p["dist"])})
        s.start_motion(motion)
        yield from self._pause(6, lambda: motion.done or s.motion is not motion)
        yield from self._calm()
        if trip:
            x, y, yaw, speed, style = trip
            job = self.pool.submit(self.route, x, y, (0.14, 0.0))
            yield from self._pause(5, job.done)
            if not job.exception(0):
                self._run(self._travel(job.result(), style, speed, yaw), free_arms=style == "normal")
                yield
                return
        self._rest()

    def _react(self):
        """自动闪避反射：每个控制周期检查一次威胁。"""
        enemy = self.sim.enemy
        threat = enemy and self.can_evade and enemy.threat()
        if not threat:
            return
        kind, side = threat
        forward = left = 0.0
        if kind == "dodge":  # 垂直于弹道，优先远离弹道的一侧；空间不足则换另一侧
            c, sn = np.cos(self.sim.yaw), np.sin(self.sim.yaw)
            n = np.array([-enemy.dir[1], enemy.dir[0]]) * (1 if side >= 0 else -1)
            forward, left = float(c * n[0] + sn * n[1]), float(-sn * n[0] + c * n[1])
            need = evasion.DODGE["dist"]
            if self.room(forward, left, need) < 0.7 < self.room(-forward, -left, need):
                forward, left = -forward, -left
        enemy.log[-1]["evaded"] = kind
        self.evade(kind, forward, left)

    def stand_up(self):
        self._run(self._stand())

    def get_up(self):
        self.fallen = False
        self._run(self._get_up())

    @staticmethod
    def _pause(seconds, until=lambda: False):
        for _ in range(int(seconds / CTRL_DT)):
            if until():
                return
            yield

    def _facing(self):
        return np.array([np.cos(self.sim.yaw), np.sin(self.sim.yaw)])

    def _use_planner(self, *cmd, **kw):
        """切换到规划器驱动；已在使用时平滑过渡到新指令。"""
        self.planned.command(*cmd, **kw)
        if self.sim.motion is not self.planned:
            self.sim.start_motion(self.planned)

    def _rise(self):
        """从下蹲或弯腰恢复站直，之后才能迈步。"""
        s, self.rising = self.sim, True
        while s.motion is None and (s.height < STAND_HEIGHT - 0.01 or np.abs(s.torso).max() > 0.02):
            yield
        self.rising = False

    def _calm(self, timeout=8.0):
        """从任意全身姿态停下、站直。"""
        s = self.sim
        if rot(s.data.qpos[3:7])[2, 2] < 0.65:  # 趴着或爬行时先停稳、撑成手膝着地；边爬边起身容易摔倒
            self._use_planner("crawl", speed=0.0)
            yield from self._pause(2.5)
        self._use_planner("idle")
        yield from self._pause(0.4)
        calm = 0
        for _ in range(int(timeout / CTRL_DT)):
            calm = calm + 1 if s.upright and np.linalg.norm(s.data.qvel[:2]) < 0.15 else 0
            if calm > 10:
                break
            yield

    def _rest(self, neutral=False):
        """交还给平衡策略，静止站立。"""
        self.sim.stop_motion()
        self.sim.height, self.sim.torso, self.sim.cmd = STAND_HEIGHT, np.zeros(3), np.zeros(3)
        if neutral:
            self.stand_neutral()
        self.hold()

    def _stand(self, neutral=True):
        yield from self._calm()
        self._rest(neutral)

    TILT, SIDLE = 0.965, 0.3  # 迈步时允许的最大倾斜（余弦）；超过此距离改为侧走

    def _tilt_ok(self):
        return rot(self.sim.data.qpos[3:7])[2, 2] > self.TILT

    def _steady(self):
        v = self.sim.data.qvel
        return self._tilt_ok() and np.linalg.norm(v[:3]) < 0.08 and np.linalg.norm(v[3:6]) < 0.25

    def _sidle(self, goal):
        """朝向不变，侧走或倒走到目标附近。"""
        s, face = self.sim, self._facing()
        for _ in range(int(6 / CTRL_DT)):
            delta = goal - s.pos[:2]
            dist = np.linalg.norm(delta)
            if dist < self.SIDLE - 0.02:
                break
            self._use_planner("slow_walk", np.round(delta / dist, 1), face, 0.5)
            yield
        yield from self._calm()

    def _step(self, x, y, turn, force=False):
        """用几个干脆的步子挪到 (x, y) 并转过 turn 弧度；已足够接近时不动。"""
        s, final, goal = self.sim, self.sim.yaw + turn, np.array([x, y])
        if np.linalg.norm(s.pos[:2] - goal) > self.SIDLE:
            yield from self._sidle(goal)
            turn += wrap(final - s.yaw - turn)
        for near, aligned in ((0.07, 0.1), (0.13, 0.17)):
            if not force and np.linalg.norm(s.pos[:2] - goal) < near and abs(turn) < aligned:
                break
            self.steps.plan(s.data.qpos[:36].copy(), x, y, turn)
            s.start_motion(self.steps)
            yield from self._pause(60, lambda: self.steps.done or not self._tilt_ok())
            if not self._tilt_ok():  # 失去平衡：改用规划器的站立动作稳住
                yield from self._calm()
            turn, force = wrap(final - s.yaw), False
        if s.motion is not None:
            yield from self._pause(1.0, self._steady)

    def _turn(self, angle, force=False):
        yield from self._rise()
        if self.sim.motion is not None:
            yield from self._calm()
        yield from self._step(*self.sim.pos[:2], angle, force)
        self._rest()

    def _correct(self):
        """站立时被推离原位后走回去。"""
        x, y, yaw = self.target
        yield from self._step(x, y, wrap(yaw - self.sim.yaw))
        self._rest()

    def _cruise(self, vx, vy, wz):
        """按机体方向恒速移动，直到被打断。"""
        s = self.sim
        yield from self._rise()
        speed, angle, yaw = float(np.hypot(vx, vy)), np.arctan2(vy, vx), s.yaw
        if speed < 0.05:
            while wz:
                yield from self._step(*s.pos[:2], np.copysign(np.pi / 2, wz))
        k = 0
        while True:
            if k % 10 == 0:
                self._use_planner("walk" if speed > 0.45 else "slow_walk", (np.cos(yaw + angle), np.sin(yaw + angle)),
                                  (np.cos(yaw), np.sin(yaw)), np.interp(speed, WALK_SPEED, WALK_INPUT))
            k += 1
            yaw += wz * CTRL_DT
            yield

    def _travel(self, path, style, speed, yaw):
        s, normal = self.sim, style == "normal"
        yield from self._rise()
        goal, length = path[-1], len(path) * 0.05
        gait = base = "walk" if normal or style == "run" else style
        if normal:
            speed = float(np.clip(speed or 0.7, 0.2, 1.1))
            base = gait = "walk" if speed > 0.45 else "slow_walk"
            pace = float(np.interp(speed, WALK_SPEED, WALK_INPUT))
        else:
            _, default, lo, hi = STYLES[style]
            pace = -1.0 if default is None else float(np.clip(speed or default, lo, hi))
        follower = Follower(path, 0.5)
        far = not normal or length > 0.75  # 很近时直接迈几步过去
        if far:
            ahead = path[min(12, len(path) - 1)] - s.pos[:2]
            off = wrap(np.arctan2(ahead[1], ahead[0]) - s.yaw)
            if abs(off) > 1.0:  # 方向差得多：先转身；差得少：边走边转
                if s.motion is not None:
                    yield from self._calm()
                yield from self._step(*s.pos[:2], off)
        elif s.motion is not None:
            yield from self._calm()
        heading, best, since = None, np.inf, s.time - 9
        while far:
            ahead, dist = follower.update(s.pos[:2])
            delta = ahead - s.pos[:2]
            # 到达（停下时会向前滑半步）；或在终点附近已开始远离（刹不住时不掉头）
            best = min(best, dist)
            if dist < 0.5 or (best < 0.8 and dist > best + 0.1):
                break
            tight = follower.tight(s.world, 0.9)
            follower.ahead = 5 if tight else 14 if gait == "run" else 10
            if normal or style == "run":  # 狭窄、急弯处慢走，跑步在终点前先减速为走
                # 只在前方开阔平坦时全速跑。步态至少保持 1.5 秒，避免来回切换
                open_ahead = dist > 1.5 and not follower.tight(s.world, 2.5) and not s.world.demanding(follower.next(2.5))
                pick = ("slow_walk" if tight and not s.world.demanding(follower.next(1.0)) else
                        "run" if style == "run" and open_ahead else base)
                if pick != gait and (s.time - since > 1.5 or gait == "run"):
                    gait, heading, since = pick, None, s.time
            want = np.arctan2(delta[1], delta[0])
            off = wrap(want - s.yaw)
            if abs(off) > 1.3 and s.upright:  # 急弯：停下转身再走
                yield from self._calm()
                yield from self._step(*s.pos[:2], wrap(want - s.yaw))
                heading = None
            elif heading is None or abs(wrap(want - heading)) > 0.06:
                # 方向变化够大才更新，避免频繁重新规划
                heading, d = want, (np.cos(want), np.sin(want))
                fits = gait == style or (normal and gait == base)
                self._use_planner(gait, d, d, pace if fits else 0.6 if gait == "slow_walk" else -1.0)
            yield
        if far:
            yield from self._calm()
        if np.linalg.norm(goal - s.pos[:2]) < 0.9:
            yield from self._step(*goal, 0.0 if yaw is None else wrap(yaw - s.yaw))
        self._rest(neutral=not normal)

    def _take_pose(self, name):
        self._use_planner(name, height=POSES[name][1])
        yield from self._pause(4.0)
        self.pose, self.mode = name, "pose"

    def _punch(self, name, seconds):
        self._use_planner("boxing_idle")
        yield from self._pause(1.2)
        self._use_planner(name, (0, 0), self._facing())
        yield from self._pause(seconds)
        self._use_planner("boxing_idle")
        yield from self._pause(1.0)
        yield from self._stand()

    def _get_up(self):
        s = self.sim
        s.motion, s.limp = None, True
        yield from self._pause(3.0, lambda: np.abs(s.data.qvel).max() < 0.5)
        for _ in range(3):
            if rot(s.data.qpos[3:7])[2, 0] > -0.6:  # 胸口没有朝下，先翻身
                roll = RollOver(self.tracker)
                s.start_motion(roll)
                yield from self._pause(4.0, lambda: roll.done)
            self.planned.command("crawl", speed=0.0)
            s.start_motion(self.planned)
            yield from self._pause(3.5)
            self.planned.command("idle")
            yield from self._pause(6.0, lambda: s.upright)
            if s.upright:
                yield from self._pause(0.8)
                yield from self._stand()
                return
        s.motion, s.limp, self.fallen = None, True, True
        self.mode = "fallen"

    # ---- 状态 ----
    def hand_pos(self, side: str) -> np.ndarray:
        d, b = self.sim.data, self.hand[side]
        return d.xpos[b] + d.xmat[b].reshape(3, 3) @ self.hand_offset

    def pose_error(self) -> tuple[float, float]:
        """到当前目标的（距离, 朝向误差）。"""
        dist = float(np.linalg.norm(self.target[:2] - self.sim.pos[:2]))
        return dist, abs(wrap(self.target[2] - self.sim.yaw)) if self.mode == "hold" else 0.0

    def arrived(self) -> bool:
        return self.mode == "hold"

    @property
    def cruising(self) -> bool:
        return self.script is not None and self.script.gi_code.co_name == "_cruise"

    def arms_settled(self, tol=0.08) -> bool:
        if self.script is not None and self.sim.motion is not None:  # 边走边动时手臂会随步伐晃动，只看指令
            return self.tracker.arm_weight == 1 and bool(np.all(self.sim.arm_target == self.arm_goal))
        return bool(np.abs(self.arm_goal - self.sim.data.qpos[7 + N_LOWER:]).max() < tol)

    def posture_settled(self) -> bool:
        return self.sim.height == self.height_goal and bool(np.all(self.sim.torso == self.torso_goal))

    # ---- 50Hz 更新 ----
    def _balance_command(self) -> np.ndarray:
        """站立时的迈步指令：只在被推动时用来稳住身体，平静后再走回原位。"""
        s = self.sim
        if self.mode != "hold" or self.height_goal != STAND_HEIGHT or self.torso_goal.any():
            return np.zeros(3)
        delta = self.target[:2] - s.pos[:2]
        dist, yaw_err = float(np.linalg.norm(delta)), wrap(self.target[2] - s.yaw)
        if dist < 0.15 and abs(yaw_err) < 0.25:
            return np.zeros(3)
        if np.linalg.norm(s.data.qvel[:2]) < 0.2 and np.linalg.norm(s.data.qvel[3:6]) < 0.4:
            self._run(self._correct(), free_arms=True)
            return np.zeros(3)
        c, sn = np.cos(s.yaw), np.sin(s.yaw)
        body = np.array([c * delta[0] + sn * delta[1], -sn * delta[0] + c * delta[1]])
        return np.array([*body * min(1.5, 0.35 / max(dist, 1e-6)), np.clip(1.8 * yaw_err, -1, 1)])

    def _overlay_arms(self):
        """全身动作期间，把单独指定的手臂姿态叠加上去；未指定时手臂随步伐自然摆动。"""
        s, t = self.sim, self.tracker
        custom = self.free_arms and (bool(self.reach) or np.abs(self.arm_goal - ARM_DEFAULT).max() > 0.02)
        if custom and t.arm_weight == 0:
            s.arm_target = s.data.qpos[7 + N_LOWER:].copy()
        t.arm_weight = float(np.clip(t.arm_weight + (0.1 if custom else -0.04), 0, 1))
        self._move_arms()
        t.arms = s.arm_target

    def _move_arms(self):
        self._solve_reach()
        lim = JOINT_SPEED * CTRL_DT
        self.sim.arm_target = np.clip(self.arm_goal, self.sim.arm_target - lim, self.sim.arm_target + lim)

    def _solve_reach(self):
        """每个控制周期做一步阻尼最小二乘逆运动学。"""
        m, d = self.sim.model, self.sim.data
        for side, point in self.reach.items():
            sl = ARM[side]
            hand = self.hand_pos(side)
            jac = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jac, None, hand, self.hand[side])
            first = 6 + N_LOWER + sl.start
            J = jac[:, first:first + 7]
            step = np.clip(point - hand, -0.1, 0.1) * 4.0 * CTRL_DT
            inv = J.T @ np.linalg.inv(J @ J.T + 0.002 * np.eye(3))
            q = self.arm_goal[sl]
            dq = inv @ step + (np.eye(7) - inv @ J) @ (ARM_DEFAULT[sl] - q) * 0.2 * CTRL_DT
            lo, hi = self.sim.arm_range[sl].T
            q = np.clip(q + dq, lo + 0.05, hi - 0.05)
            # 目标不超前实际太多，避免够不到时积分饱和
            actual = d.qpos[7 + N_LOWER:][sl]
            self.arm_goal[sl] = np.clip(q, actual - 0.4, actual + 0.4)

    def _update(self):
        s = self.sim
        # 起身时参考动作会短暂领先于机器人，持续失控才算摔倒
        self.lost_time = self.lost_time + CTRL_DT if s.fallen else 0.0
        lost = self.lost_time > (1.0 if hasattr(s.motion, "tracker") else 0.0)
        if not lost:
            self._react()
        if self.script is not None:
            recovering = self.script.gi_code.co_name == "_get_up"
            if recovering or not lost:
                script = self.script
                try:
                    next(script)
                except StopIteration:
                    if self.script is script:
                        self.script = None
                if s.motion is not None or s.limp:
                    self._overlay_arms()
                    return
        if lost and self.mode != "fallen":
            self.fallen, self.mode, self.script, self.pose = True, "fallen", None, None
            s.motion, s.limp = None, True
        if s.motion is not None or s.limp:
            return
        if self.mode == "motion":  # 动作刚结束，在新位置站住
            self.hold()
        cmd = self._balance_command()
        s.cmd = s.cmd + np.clip(cmd - s.cmd, -0.06, 0.06) if cmd.any() else cmd
        height_goal, torso_goal = (STAND_HEIGHT, np.zeros(3)) if self.rising else (self.height_goal, self.torso_goal)
        s.height = float(np.clip(height_goal, s.height - HEIGHT_SPEED * CTRL_DT, s.height + HEIGHT_SPEED * CTRL_DT))
        lim = TORSO_SPEED * CTRL_DT
        s.torso = np.clip(torso_goal, s.torso - lim, s.torso + lim)
        self._move_arms()

    def step(self):
        if self.sim.counter % DECIMATION == 0:
            self._update()
        self.sim.step()
