"""暴露给大模型的技能。除非注明，每个技能阻塞到动作完成，并返回实际结果。"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from .controller import EVASIONS, MIN_HEIGHT, MOTIONS, POSES, PUNCHES, STYLES, NoRoute, wrap
from .enemy import ATTACKS, MUZZLE
from .runtime import Runtime, SkillError
from .whole_body import N_LOWER, STAND_HEIGHT, rot

_num = {"type": "number"}
# 躯干侧倾的实际角度约为指令的一半
SIDE_GAIN = 0.5 / np.radians(14)


def _tool(name, description, props=None, required=()):
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": props or {}, "required": list(required)}}


def _need(value, name) -> float:
    if not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} 必须是数字")
    return float(value)


class Skills:
    SIDES = {"left": (0, 1), "right": (0, -1), "back": (-1, 0), "forward": (1, 0)}

    def __init__(self, rt: Runtime):
        self.rt, self.ctl, self.sim = rt, rt.ctl, rt.sim
        self.joints = {n: np.degrees(r).round().astype(int).tolist()
                       for n, r in zip(self.sim.arm_names, self.sim.arm_range)}
        self.tools = self._schemas()
        self.stop_at = self.sim.pos[:2]

    def _schemas(self):
        limits = "，".join(f"{n} {r}" for n, r in self.joints.items())
        joints = {"type": "object", "description": "手臂关节名 -> 角度（度）", "additionalProperties": _num}
        posture = {
            "height": {**_num, "description": f"骨盆高度（米），{STAND_HEIGHT} 为站直，0.5 半蹲，{MIN_HEIGHT} 深蹲"},
            "lean_forward": {**_num, "description": "躯干前倾角度，-12 到 60"},
            "lean_left": {**_num, "description": "躯干向左侧倾角度，-14 到 14"},
            "twist_left": {**_num, "description": "躯干向左扭转角度，-60 到 60"}}
        actions = "；".join(f"{k}：{v}" for k, v in MOTIONS.items())
        styles = "，".join(f"{k} {v[0]}" for k, v in STYLES.items())
        return [
            _tool("get_state", "读取机器人位姿、姿态、双手位置、手臂关节角度，以及场景中各物体的位置。"),
            _tool("look", "用头部相机拍一张照片，看机器人前方。"),
            _tool("walk_to", "走（或跑、爬）到世界坐标 (x, y)，会自动规划路线绕开障碍物，能走斜坡和碎石路。超过 5 厘米的台阶走不了，没有路线时会报错。"
                  "目标是物体时会停在它旁边约 0.4 米处；想离远些可设 stop_distance。",
                  {"x": _num, "y": _num,
                   "stop_distance": {**_num, "description": "在离该点多远处停下（米），默认 0"},
                   "face_deg": {**_num, "description": "到达后的朝向（世界坐标，度），默认保持行进方向"},
                   "style": {"type": "string", "enum": ["normal", *STYLES],
                             "description": f"移动方式，默认 normal。{styles}。"
                                            "非 normal 时手臂由该动作控制，到达后自动站直"},
                   "speed": {**_num, "description": "米/秒。normal：0.3 慢走，0.7 正常（默认），1.1 快走；"
                             "run：1.5 到 3，默认 2；其他风格一般不用设"},
                   "wait": {"type": "boolean", "description": "默认 true。设为 false 时立即返回，"
                            "可以边走边做手臂动作、说话或观察，之后用 wait 等待到达"}}, ("x", "y")),
            _tool("move_velocity", "按机器人自身方向以恒定速度移动一段时间，用于后退、侧移、走弧线或绕圈。",
                  {"forward": {**_num, "description": "米/秒，-0.8 到 1.1"},
                   "left": {**_num, "description": "米/秒，-0.8 到 0.8"},
                   "turn_left": {**_num, "description": "度/秒，-65 到 65"},
                   "seconds": {**_num, "description": "持续时间，最长 20"},
                   "wait": {"type": "boolean", "description": "默认 true；false 时立即返回，会一直移动到调用 stop"}},
                  ("seconds",)),
            _tool("turn", "原地转动，正数向左（逆时针）。", {"degrees": _num}, ("degrees",)),
            _tool("wait", "等待正在进行的行走结束；给出 seconds 时则等待这么久。", {"seconds": _num}),
            _tool("stop", "立即停止移动，原地站住。"),
            _tool("set_posture", "下蹲、起身、弯腰、侧倾或扭转身体，并保持。未给出的项不变。行走时会自动站直。", posture),
            _tool("move_joints", f"把手臂关节移动到指定角度并保持，未列出的关节不变。关节范围（度）：{limits}。",
                  {"joints": joints}, ("joints",)),
            _tool("play_motion", "按顺序播放一串自编关键帧，每帧可同时包含手臂关节和身体姿态。"
                  "用于挥手、鞠躬、体操、自编舞等。手臂关节最快约 140 度/秒，升降约 0.35 米/秒，躯干约 57 度/秒，"
                  "每帧时间要够用，否则动作做不完整。",
                  {"keyframes": {"type": "array", "items": {
                      "type": "object", "properties": {
                          "joints": joints, **posture, "seconds": {**_num, "description": "该帧持续时间"}},
                      "required": ["seconds"]}},
                   "repeat": {"type": "integer", "description": "重复次数，默认 1，最多 20"}}, ("keyframes",)),
            _tool("perform", f"表演一整套预训练的全身动作。会先自动站直、摆正双脚。可选：{actions}。",
                  {"action": {"type": "string", "enum": list(MOTIONS)}}, ("action",)),
            _tool("hold_pose", "摆出并保持一个全身姿势，直到执行下一个动作（会自动先站起来）。",
                  {"pose": {"type": "string", "enum": list(POSES),
                            "description": "，".join(f"{k} {v[0]}" for k, v in POSES.items())}}, ("pose",)),
            _tool("punch", "原地出拳一段时间，结束后站直。",
                  {"kind": {"type": "string", "enum": list(PUNCHES),
                            "description": "，".join(f"{k} {v}" for k, v in PUNCHES.items())},
                   "seconds": {**_num, "description": "持续时间，默认 4，最长 20"}}, ("kind",)),
            _tool("evade", "做一次机动闪避动作，之后自动站稳。" + "；".join(f"{k}：{v}" for k, v in EVASIONS.items()) + "。",
                  {"kind": {"type": "string", "enum": list(EVASIONS)},
                   "direction": {"type": "string", "enum": list(self.SIDES), "description": "仅 dodge 使用，默认 left"}},
                  ("kind",)),
            _tool("auto_evade", "开关自动闪避反射（默认开）。开启时遇到攻击会自行侧闪、跳跃或滑铲，走路途中也有效，闪完继续走。",
                  {"on": {"type": "boolean"}}, ("on",)),
            _tool("enemy_attack", "让敌方炮塔开火，用于练习闪避，仅 arena 场景可用。返回每发是否命中。"
                  + "；".join(f"{k}：{v[0]}" for k, v in ATTACKS.items()) + "。",
                  {"kind": {"type": "string", "enum": [*ATTACKS, "random"], "description": "默认 random"},
                   "count": {"type": "integer", "description": "发数，默认 1，最多 20"}}),
            _tool("reach", "把手掌移动到机器人坐标系中的一点并保持：forward 向前，left 向左，up 为离地高度（米）。"
                  "手臂伸展约 0.5 米，站立时肩高约 1.1 米；目标较低时先用 set_posture 下蹲或前倾。",
                  {"hand": {"type": "string", "enum": ["left", "right"]},
                   "forward": _num, "left": _num, "up": _num}, ("hand", "forward", "left", "up")),
            _tool("neutral", "双臂自然下垂，身体站直。行走途中也可以用来放下手臂。"),
            _tool("get_up", "摔倒后自己爬起来，可从任何方向摔倒的状态恢复。"),
            _tool("reset_robot", "把机器人重置到原点站好。只在摔倒且 get_up 失败后使用。"),
        ]

    def run(self, name: str, args: dict):
        """执行技能，返回 (content, is_error)，可直接作为 tool_result。"""
        if name not in {t["name"] for t in self.tools}:
            return f"没有名为 {name} 的技能", True
        try:
            return getattr(self, name)(**args), False
        except (SkillError, NoRoute) as e:
            return str(e), True
        except (TypeError, ValueError, KeyError, AttributeError) as e:
            return f"参数错误：{e}", True

    # ---- 感知 ----
    def _pose(self) -> str:
        x, y, _ = self.sim.pos
        return f"当前位置 ({x:.2f}, {y:.2f})，朝向 {np.degrees(self.sim.yaw):.0f}°"

    def _to_robot(self, p):
        dx, dy = p[0] - self.sim.pos[0], p[1] - self.sim.pos[1]
        c, s = np.cos(self.sim.yaw), np.sin(self.sim.yaw)
        return c * dx + s * dy, -s * dx + c * dy, p[2]

    def get_state(self):
        def read():
            moving = ("已摔倒" if self.ctl.fallen else f"保持姿势 {self.ctl.pose}" if self.ctl.pose
                      else "站定" if self.ctl.arrived() else "移动中")
            up = rot(self.sim.data.body("torso_link").xquat)[2, 2]
            lines = [f"场景：{self.sim.world.description}",
                     f"{self._pose()}，{moving}，骨盆离地 {self.sim.altitude:.2f}，脚下地面高 "
                     f"{self.sim.pos[2] - self.sim.altitude:.2f}，"
                     f"躯干倾斜 {np.degrees(np.arccos(np.clip(up, -1, 1))):.0f}°"]
            for side, cn in (("left", "左手"), ("right", "右手")):
                f, l, u = self._to_robot(self.ctl.hand_pos(side))
                lines.append(f"{cn}：前 {f:.2f}，左 {l:.2f}，高 {u:.2f}")
            q = np.degrees(self.sim.data.qpos[7 + N_LOWER:])
            lines.append("手臂关节（度）：" + "，".join(f"{n} {v:.0f}" for n, v in zip(self.sim.arm_names, q)))
            lines.append("物体（世界坐标，距离，相对机器人方位，正为左）：")
            for name, (shape, p, radius) in self.sim.world.objects.items():
                f, l, _ = self._to_robot(p)
                lines.append(f"  {name}：({p[0]:.2f}, {p[1]:.2f}, 中心高 {p[2]:.2f})，{shape}，半径 {radius:.2f}，"
                             f"距离 {np.hypot(f, l):.2f}，方位 {np.degrees(np.arctan2(l, f)):.0f}°")
            return "\n".join(lines)
        return self.rt.call(read)

    def look(self):
        buf = io.BytesIO()
        Image.fromarray(self.rt.snapshot("head")).save(buf, "JPEG", quality=85)
        return [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.b64encode(buf.getvalue()).decode()}}]

    def _ready(self, interrupt=False, arms_only=False, chain=False):
        """确保机器人可以执行下一个动作。

        interrupt: 允许打断正在进行的移动；arms_only: 只动手臂，普通行走途中也可以；
        chain: 普通行走途中直接衔接，不先停下。
        """
        if self.rt.call(lambda: self.ctl.fallen):
            raise SkillError("机器人摔倒了，请调用 get_up 爬起来")
        if self.rt.call(lambda: self.ctl.script is None and self.sim.motion is None):
            return
        moving, free = self.rt.call(lambda: (self.ctl.script is not None, self.ctl.free_arms))
        if moving and free and (arms_only or chain):
            return
        if moving and not interrupt:
            raise SkillError("正在移动，现在不能做这个动作。请先用 wait 等它结束，或用 stop 停下")
        self.rt.call(self.ctl.stop)
        self.rt.wait(self.ctl.arrived, 20)

    # ---- 移动 ----
    def walk_to(self, x, y, stop_distance=0.0, face_deg=None, speed=None, style="normal", wait=True):
        goal = np.array([_need(x, "x"), _need(y, "y")])
        gap = max(0.0, _need(stop_distance, "stop_distance"))
        if style != "normal" and style not in STYLES:
            raise SkillError(f"没有这种移动方式，可选：normal, {', '.join(STYLES)}")
        speed = _need(speed, "speed") if speed else None
        self._ready(interrupt=True, chain=style == "normal")
        yaw = None if face_deg is None else np.radians(_need(face_deg, "face_deg"))

        # 规划可能要几百毫秒，放在仿真线程之外
        delta = goal - self.rt.call(lambda: self.sim.pos[:2])
        dist = float(np.linalg.norm(delta))
        path = self.ctl.route(*(goal - delta * min(1.0, gap / max(dist, 1e-6))))
        stop = path[-1]

        def start():
            face = yaw
            if yaw is None and np.linalg.norm(goal - stop) > 0.1:  # 停在物体旁时面向它
                face = float(np.arctan2(*(goal - stop)[::-1]))
            self.ctl.goto(*stop, face, speed, style)
        self.rt.call(start)
        self.stop_at, dist = stop, len(path) * 0.05
        if not wait:
            return f"已出发，路程约 {dist:.1f} 米。"
        pace = 0.5 * min(speed or 0.7, 1.1) if style == "normal" else 0.2
        return self._wait_arrival(20 + 1.5 * dist / max(0.15, pace))

    def _wait_arrival(self, timeout):
        if not self.rt.wait(self.ctl.arrived, timeout):
            self.rt.call(self.ctl.stop)
            self.rt.wait(self.ctl.arrived, 15)
            raise SkillError(f"没能按时到达，可能被挡住，已停下。{self.rt.call(self._pose)}")
        off = float(np.linalg.norm(self.stop_at - self.rt.call(lambda: self.sim.pos[:2])))
        note = f"（离计划停止点还有 {off:.1f} 米，坡面上难以精确到位）" if off > 0.2 else ""
        return f"已到达并站定{note}。" + self.rt.call(self._pose)

    def move_velocity(self, seconds, forward=0.0, left=0.0, turn_left=0.0, wait=True):
        v = _need(forward, "forward"), _need(left, "left"), np.radians(_need(turn_left, "turn_left"))
        seconds = float(np.clip(_need(seconds, "seconds"), 0, 20))
        if wait and np.hypot(v[0], v[1]) < 0.05:
            return self.turn(turn_left * seconds)
        self._ready(interrupt=True, chain=True)
        self.rt.call(lambda: self.ctl.velocity(*v))
        if not wait:
            return "正在移动，调用 stop 才会停下。"
        self.rt.sleep(seconds)
        return self.stop()

    def turn(self, degrees):
        angle = float(np.clip(_need(degrees, "degrees"), -1080, 1080))
        self._ready(interrupt=True, chain=True)
        self.rt.call(lambda: self.ctl.turn_by(np.radians(angle)))
        if not self.rt.wait(self.ctl.arrived, 12 + abs(angle) / 40):
            self.rt.call(self.ctl.stop)
            raise SkillError("转身没有完成。" + self.rt.call(self._pose))
        return "转身完成。" + self.rt.call(self._pose)

    def wait(self, seconds=None):
        if seconds is not None:
            self.rt.sleep(float(np.clip(_need(seconds, "seconds"), 0, 30)))
            return self.rt.call(self._pose)
        if self.rt.call(lambda: self.ctl.cruising):
            raise SkillError("正在恒速移动，不会自行结束，请用 stop")
        if self.rt.call(lambda: self.ctl.pose):
            return "没有在移动，正保持姿势。"
        return self._wait_arrival(60)

    def stop(self):
        self.rt.call(self.ctl.stop)
        self.rt.sleep(0.8)
        self.rt.wait(self.ctl.arrived, 15)
        return "已停下。" + self.rt.call(self._pose)

    # ---- 身体动作 ----
    def _arms(self, joints: dict):
        unknown = set(joints) - set(self.joints)
        if unknown:
            raise SkillError(f"未知或不可控的关节：{sorted(unknown)}")
        return {k: float(np.radians(_need(v, k))) for k, v in joints.items()}

    @staticmethod
    def _posture(height=None, lean_forward=None, lean_left=None, twist_left=None):
        lean = (None if lean_left is None else -np.radians(_need(lean_left, "lean_left")) * SIDE_GAIN,
                None if lean_forward is None else np.radians(_need(lean_forward, "lean_forward")) * 1.1,
                None if twist_left is None else np.radians(_need(twist_left, "twist_left")) * 1.1)
        return None if height is None else _need(height, "height"), lean

    def set_posture(self, **posture):
        height, lean = self._posture(**posture)
        self._ready()
        self.rt.call(lambda: self.ctl.set_posture(height, lean))
        self.rt.wait(self.ctl.posture_settled, 6)
        self.rt.sleep(0.5)
        return f"姿态已到位并保持，骨盆高 {self.rt.call(lambda: self.sim.pos[2]):.2f} 米。"

    def move_joints(self, joints):
        rad = self._arms(joints)
        self._ready(arms_only=True)
        self.rt.call(lambda: self.ctl.set_arms(rad))
        if self.rt.wait(self.ctl.arms_settled, 4):
            return "已到位并保持。"
        q = self.rt.call(lambda: np.degrees(self.sim.data.qpos[7 + N_LOWER:]).round())
        now = {n: int(q[self.sim.arm_names.index(n)]) for n in joints}
        raise SkillError(f"没有完全到位（可能碰到身体或超出范围），实际角度：{now}")

    def play_motion(self, keyframes, repeat=1):
        frames = []
        for k in keyframes:  # 先检查全部参数，避免做到一半才报错
            k = dict(k)
            seconds = float(np.clip(_need(k.pop("seconds"), "seconds"), 0.05, 10))
            frames.append((self._arms(k.pop("joints", {})), self._posture(**k), seconds))
        repeat = int(np.clip(repeat, 1, 20))
        body = any(v is not None for _, (height, lean), _ in frames for v in (height, *lean))
        self._ready(arms_only=not body)
        for _ in range(repeat):
            for arms, posture, seconds in frames:
                self.rt.call(lambda: (self.ctl.set_arms(arms), self.ctl.set_posture(*posture)))
                self.rt.sleep(seconds)
        return f"播放完成，共 {len(frames)} 帧 × {repeat} 次，保持在最后一帧。"

    def perform(self, action):
        if action not in MOTIONS:
            raise SkillError(f"没有这个动作，可选：{list(MOTIONS)}")
        self._ready(interrupt=True)
        self.neutral()
        # 先迈两步摆正双脚：实测能明显提高武术动作的成功率
        self.rt.call(self.ctl.square_up)
        self.rt.wait(self.ctl.arrived, 8)
        self.rt.sleep(0.6)
        self.rt.call(lambda: self.ctl.play(action))
        self.rt.wait(lambda: self.sim.motion is None, 40)
        self.rt.call(self.ctl.relax)
        self.rt.sleep(1.5)
        return "表演完成，已站稳。" + self.rt.call(self._pose)

    def evade(self, kind, direction="left"):
        if kind not in EVASIONS or direction not in self.SIDES:
            raise SkillError(f"kind 可选：{', '.join(EVASIONS)}；direction 可选：{', '.join(self.SIDES)}")
        self._ready(interrupt=True)
        self.neutral()
        side = self.SIDES["forward" if kind == "slide" else direction]
        if kind != "jump" and self.rt.call(lambda: self.ctl.room(*side, 1.0)) < 0.7:
            raise SkillError("这个方向空间不够，换个方向或先走到空旷处")
        start = self.rt.call(lambda: self.sim.pos[:2])
        self.rt.call(lambda: self.ctl.evade(kind, *side))
        self.rt.wait(self.ctl.arrived, 15)
        moved = float(np.linalg.norm(self.rt.call(lambda: self.sim.pos[:2]) - start))
        return f"动作完成，移动了 {moved:.1f} 米，已站稳。" + self.rt.call(self._pose)

    def _enemy(self):
        if self.sim.enemy is None:
            raise SkillError("这个场景没有敌人，请用 --scene arena 启动")
        return self.sim.enemy

    def auto_evade(self, on):
        self._enemy().auto = bool(on)
        return f"自动闪避已{'开启' if on else '关闭'}。"

    def enemy_attack(self, kind="random", count=1):
        """不打断机器人正在做的事，因此可以在行走途中（wait=false）使用。"""
        enemy = self._enemy()
        if kind != "random" and kind not in ATTACKS:
            raise SkillError(f"攻击方式可选：{', '.join(ATTACKS)}, random")
        lines, rng = [], np.random.default_rng()
        for _ in range(int(np.clip(count, 1, 20))):
            if not self.rt.wait(lambda: self.ctl.can_evade and enemy.kind is None, 20):
                raise SkillError("机器人一直没有站起来，停止开火")
            if self.rt.call(lambda: np.linalg.norm(self.sim.pos[:2] - MUZZLE)) < 4.5:
                raise SkillError("离炮塔不到 4.5 米，来不及反应，请先退远些")
            k = str(rng.choice(list(ATTACKS))) if kind == "random" else kind
            self.rt.call(lambda: enemy.fire(k))
            self.rt.wait(lambda: enemy.kind is None, 6)
            shot = self.rt.call(lambda: dict(enemy.log[-1]))
            did = EVASIONS[shot["evaded"]].split("，")[0] if shot["evaded"] else "没有闪避"
            lines.append(f"{k}：{did}，" + ("被击中" if shot["hit"] else f"躲开了，最近相距 {shot['gap']:.2f} 米"))
        self.rt.wait(lambda: self.ctl.can_evade, 10)
        hits = sum("被击中" in x for x in lines)
        return f"共 {len(lines)} 发，躲开 {len(lines) - hits} 发。\n" + "\n".join(lines)

    def reach(self, hand, forward, left, up):
        if hand not in ("left", "right"):
            raise SkillError("hand 只能是 left 或 right")
        f, l, u = _need(forward, "forward"), _need(left, "left"), _need(up, "up")
        self._ready()

        def start():
            c, s = np.cos(self.sim.yaw), np.sin(self.sim.yaw)
            x, y, _ = self.sim.pos
            p = np.array([x + c * f - s * l, y + s * f + c * l, u])
            self.ctl.reach_to(hand, p)
            return p
        p = self.rt.call(start)

        def error():
            return float(np.linalg.norm(self.ctl.hand_pos(hand) - p))
        if self.rt.wait(lambda: error() < 0.04, 5):
            return "手已到位并保持。"
        raise SkillError(f"够不到，手离目标还有 {self.rt.call(error):.2f} 米。可以走近、下蹲、前倾或扭转身体后再试。")

    def hold_pose(self, pose):
        if pose not in POSES:
            raise SkillError(f"没有这个姿势，可选：{', '.join(POSES)}")
        if self.rt.call(lambda: self.ctl.pose) is None:
            self._ready(interrupt=True)
        self.rt.call(lambda: self.ctl.take_pose(pose))
        self.rt.wait(lambda: self.ctl.mode == "pose", 8)
        return f"已摆好姿势并保持：{POSES[pose][0]}。"

    def punch(self, kind, seconds=4):
        if kind not in PUNCHES:
            raise SkillError(f"没有这种出拳方式，可选：{', '.join(PUNCHES)}")
        seconds = float(np.clip(_need(seconds, "seconds"), 1, 20))
        self._ready(interrupt=True)
        self.rt.call(lambda: self.ctl.punch(kind, seconds))
        self.rt.wait(self.ctl.arrived, seconds + 15)
        return "出拳结束，已站稳。" + self.rt.call(self._pose)

    def get_up(self):
        if not self.rt.call(lambda: self.ctl.fallen):
            return "没有摔倒，不需要爬起。"
        self.rt.call(self.ctl.get_up)
        try:
            ok = self.rt.wait(self.ctl.arrived, 60)
        except SkillError:
            if self.rt.cancel.is_set():
                raise
            ok = False
        if not ok:
            raise SkillError("试了三次都没能站起来，请用 reset_robot")
        return "已爬起来站稳。" + self.rt.call(self._pose)

    def neutral(self):
        self._ready(arms_only=True)
        if self.rt.call(lambda: self.ctl.script is not None):
            self.rt.call(self.ctl.stand_neutral)
            return "行走中，手臂已放下，随步伐自然摆动。"
        self.rt.call(self.ctl.stand_neutral)
        self.rt.wait(lambda: self.ctl.arms_settled() and self.ctl.posture_settled(), 5)
        return "已恢复自然站立。"

    def reset_robot(self):
        self.rt.call(self.ctl.reset)
        self.rt.sleep(1)
        return "已重置。" + self.rt.call(self._pose)
