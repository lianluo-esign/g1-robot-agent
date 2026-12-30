"""大模型 agent：理解指令，循环调用技能，直到任务完成。"""
from __future__ import annotations

import os

import anthropic

from .runtime import Runtime
from .skills import Skills

MODEL = os.environ.get("ROBOT_MODEL") or os.environ.get("ANTHROPIC_DEFAULT_OPUS_MODEL") or "claude-opus-5-6"
MAX_TURNS = 40

SYSTEM = """你是一台宇树 G1 人形机器人的大脑，运行在 3D 物理仿真世界里，通过工具控制身体。

坐标：世界坐标单位为米，z 轴向上。朝向 0° 指 +x，逆时针为正。机器人自身坐标中，前为 +，左为 +。
平衡和步态由底层控制器自动完成，你负责决策和动作编排。

手臂参考角度（度）：
- 自然下垂：shoulder_pitch 0，left_shoulder_roll 11 / right_shoulder_roll -11，elbow 51。
- shoulder_pitch 越负，手臂抬得越高：-90 向前平举，-150 举过头顶（此时 shoulder_roll 至少外展 20，否则碰到躯干）。
- 向侧面抬：left_shoulder_roll 为正，right_shoulder_roll 为负，90 为侧平举。
- elbow 约 85 时手臂伸直，越小弯得越多。

动作编排：
- 现成的舞蹈、武术、踢腿等用 perform；出拳用 punch；跪下、趴下用 hold_pose；跑步、爬行和各种步态用 walk_to 的 style。
- 侧闪、跳跃、滑铲用 evade。遇到攻击时底层反射会自动闪避，不需要你逐次下令；用 auto_evade 开关。
- 其他动作（鞠躬、体操、自编舞）用 play_motion 自己设计关键帧，手臂和身体配合。
- 要边走边做动作：先 walk_to 或 move_velocity 并设 wait=false，再调用手臂动作，最后 wait 或 stop。只有 normal 步态可以这样做。
- 做完动作后，除非用户要求保持，否则用 neutral 恢复自然站立。

做法：
- walk_to 会自己规划路线避开障碍物；move_velocity 不会，附近有物体时慎用。
- 不清楚环境时先用 get_state 或 look，不要猜位置。
- 表演整套动作前确认周围空地足够，不够就先走到空旷处。
- 工具返回的是实际结果；失败时根据原因调整，不要声称没做到的事已完成。
- 摔倒后调用 get_up 自己爬起来，然后继续任务。
- 手没有手指，不能抓取，只能触碰、指向和推。不能坐下、翻跟头或上下台阶；用户要求时直接说明，并提出能做的替代动作。
- 完成后用一两句话告诉用户结果。用用户的语言回答。"""


class Agent:
    def __init__(self, rt: Runtime, client=None, log=print):
        self.rt, self.skills, self.log = rt, Skills(rt), log
        self.client = client or anthropic.Anthropic()
        self.messages: list[dict] = []

    def handle(self, text: str) -> None:
        """执行一条用户指令。"""
        self.rt.cancel.clear()
        self.messages.append({"role": "user", "content": text})
        for _ in range(MAX_TURNS):
            resp = self.client.messages.create(
                model=MODEL, max_tokens=8000, system=SYSTEM, tools=self.skills.tools,
                messages=self.messages, output_config={"effort": "low"},
                cache_control={"type": "ephemeral"})
            if resp.content:
                self.messages.append({"role": "assistant", "content": resp.content})
            for block in resp.content:
                if block.type == "text" and block.text.strip():
                    self.log(f"🤖 {block.text}")
            calls = [b for b in resp.content if b.type == "tool_use"]
            if not calls:
                if resp.stop_reason != "end_turn":
                    self.log(f"[模型提前停止：{resp.stop_reason}]")
                return
            results = []
            for call in calls:
                self.log(f"   → {call.name} {call.input or ''}")
                if self.rt.cancel.is_set():
                    content, is_error = "用户要求停止，未执行", True
                else:
                    content, is_error = self.skills.run(call.name, call.input)
                self.log(f"   {'✗' if is_error else '✓'} {content if isinstance(content, str) else '[照片]'}")
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": content, "is_error": is_error})
            self.messages.append({"role": "user", "content": results})
            if self.rt.cancel.is_set():
                self.log("[已停止]")
                return
        self.log(f"[达到 {MAX_TURNS} 轮上限，已停止]")
