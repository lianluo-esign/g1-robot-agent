"""启动机器人仿真和 agent。用法见 README.md。"""
import argparse
import json
import os
import queue
import socket
import sys
import threading
from pathlib import Path

SOCKET = Path(__file__).resolve().parent / "output" / "robot.sock"
STOP = {"停", "停下", "停止", "stop", "s"}
QUIT = {"退出", "exit", "quit", "q"}

DEMO = [
    ("play_motion", {"keyframes": [  # 挥手
        {"joints": {"right_shoulder_pitch": -120, "right_shoulder_roll": -25, "right_elbow": 20}, "seconds": 1.2},
        *[{"joints": {"right_shoulder_yaw": a}, "seconds": 0.4} for a in (30, -30, 30, -30, 0)]]}),
    ("neutral", {}),
    ("play_motion", {"keyframes": [  # 鞠躬
        {"lean_forward": 45, "seconds": 1.6}, {"lean_forward": 0, "seconds": 1.4}]}),
    ("play_motion", {"repeat": 2, "keyframes": [  # 深蹲，双臂前平举
        {"height": 0.35, "joints": {"left_shoulder_pitch": -85, "right_shoulder_pitch": -85,
                                    "left_elbow": 85, "right_elbow": 85}, "seconds": 1.6},
        {"height": 0.74, "joints": {"left_shoulder_pitch": 0, "right_shoulder_pitch": 0}, "seconds": 1.5}]}),
    ("neutral", {}),
    ("walk_to", {"x": 3.0, "y": -1.5, "wait": False}),
    ("move_joints", {"joints": {"left_shoulder_roll": 80, "right_shoulder_roll": -80,
                                "left_elbow": 85, "right_elbow": 85}}),  # 边走边张开双臂
    ("wait", {}),
    ("neutral", {}),
    ("set_posture", {"height": 0.5, "lean_forward": 20}),
    ("reach", {"hand": "right", "forward": 0.4, "left": -0.1, "up": 0.66}),  # 摸箱子顶面
    ("look", {}),
    ("neutral", {}),
    ("walk_to", {"x": -3.0, "y": 3.0, "style": "run"}),  # 自动绕开蓝柱
    ("walk_to", {"x": -3.0, "y": 0.0, "style": "crawl"}),
    ("walk_to", {"x": 0.0, "y": 0.0, "style": "zombie", "face_deg": 0}),
    ("punch", {"kind": "random_punches", "seconds": 4}),
    ("hold_pose", {"pose": "kneel_one"}),
    ("hold_pose", {"pose": "lie_facedown"}),
    ("perform", {"action": "front_kick"}),
    ("perform", {"action": "kungfu"}),
    ("perform", {"action": "macarena"}),
]


def main():
    ap = argparse.ArgumentParser(description="G1 人形机器人仿真 + 大模型 agent")
    ap.add_argument("task", nargs="*", help="直接执行的指令；省略则进入对话")
    ap.add_argument("--demo", action="store_true", help="不用大模型，播放一段预设动作")
    ap.add_argument("--listen", action="store_true", help="窗口常驻，接收 send.py 发来的动作命令（不用大模型）")
    ap.add_argument("--headless", action="store_true", help="不显示窗口")
    ap.add_argument("--scene", default="basic", metavar="场景", help="basic、forest、maze、slopes、rough、stairs、course")
    ap.add_argument("--skin", default="default", choices=["default", "mecha"], help="机器人外观")
    ap.add_argument("--record", metavar="文件.mp4", help="录制视频")
    args = ap.parse_args()

    from robot_agent.runtime import Runtime  # 较慢，解析参数后再导入
    from robot_agent.world import SCENES
    if args.scene not in SCENES:
        ap.error(f"没有这个场景，可选：{', '.join(SCENES)}")
    rt = Runtime(viewer=not args.headless, record=args.record, realtime=not (args.headless and args.demo),
                 scene=args.scene, skin=args.skin)

    def demo():
        from robot_agent.skills import Skills
        skills = Skills(rt)
        rt.sleep(1)
        for name, a in DEMO:
            content, err = skills.run(name, a)
            print(f"{'✗' if err else '✓'} {name}: {content if isinstance(content, str) else '[照片]'}", flush=True)
        rt.sleep(1)

    def listen():
        """逐条执行本机 send.py 发来的技能。套接字仅当前用户可访问。"""
        from robot_agent.skills import Skills
        skills = Skills(rt)
        busy = threading.Lock()

        def serve(conn):
            with conn, conn.makefile("rw", encoding="utf-8") as f:
                try:
                    name, a = json.loads(f.readline())
                    if name == "interrupt":  # 打断正在执行的动作
                        rt.cancel.set()
                        content, err = "已发出停止信号", False
                    else:
                        with busy:
                            rt.cancel.clear()
                            content, err = skills.run(name, a)
                except (ValueError, TypeError) as e:
                    content, err = f"命令格式错误：{e}", True
                text = content if isinstance(content, str) else "[照片]"
                print(f"{'✗' if err else '✓'} {text}", flush=True)
                try:
                    f.write(json.dumps([text, err], ensure_ascii=False) + "\n")
                    f.flush()
                except OSError:
                    pass  # 客户端已断开

        SOCKET.parent.mkdir(exist_ok=True)
        SOCKET.unlink(missing_ok=True)
        with socket.socket(socket.AF_UNIX) as server:
            old = os.umask(0o177)
            server.bind(str(SOCKET))
            os.umask(old)
            server.listen()
            server.settimeout(0.5)
            print(f"等待命令：{SOCKET}", flush=True)
            while not rt.closing.is_set():
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    continue
                conn.settimeout(None)
                threading.Thread(target=serve, args=(conn,), daemon=True).start()
        SOCKET.unlink(missing_ok=True)

    def chat():
        import anthropic
        from robot_agent.agent import Agent
        try:
            agent = Agent(rt)
        except anthropic.AnthropicError as e:
            print(f"无法创建大模型客户端：{e}")
            return

        def handle(text):
            try:
                agent.handle(text)
            except anthropic.APIStatusError as e:
                print(f"大模型接口返回错误 {e.status_code}：{e.message}")
            except (anthropic.AnthropicError, TypeError) as e:  # 缺少凭证时 SDK 可能抛 TypeError
                print(f"调用大模型失败：{e}")

        if args.task:
            handle(" ".join(args.task))
            return
        tasks: queue.Queue[str | None] = queue.Queue()

        def read_input():
            print("输入指令（例：走到红球旁边，向它挥手）。“停”中断动作，“退出”结束。")
            for line in sys.stdin:
                line = line.strip()
                if line.lower() in QUIT:
                    break
                if line.lower() in STOP:
                    rt.cancel.set()
                elif line:
                    tasks.put(line)
            tasks.put(None)

        threading.Thread(target=read_input, daemon=True).start()
        while (text := tasks.get()) is not None:
            handle(text)

    def worker():
        try:
            (demo if args.demo else listen if args.listen else chat)()
        finally:
            rt.closing.set()

    threading.Thread(target=worker, daemon=True).start()
    try:
        rt.run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
