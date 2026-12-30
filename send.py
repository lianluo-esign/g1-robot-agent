"""向常驻窗口（run.py --listen）发送动作命令。

用法：
  python send.py walk_to x=2 y=1 style=run
  python send.py perform action=macarena
  python send.py interrupt          # 打断当前动作
  python send.py --demo             # 依次执行整套演示
  python send.py --all              # 把每一种动作都完整做一遍（约 10 分钟，适用于 course 场景）
"""
import json
import socket
import sys

from run import DEMO, SOCKET


def send(name, args):
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(SOCKET))
        with s.makefile("rw", encoding="utf-8") as f:
            f.write(json.dumps([name, args], ensure_ascii=False) + "\n")
            f.flush()
            reply = f.readline()
    if not reply:
        raise ConnectionError("窗口已关闭")
    text, err = json.loads(reply)
    print(f"{'✗' if err else '✓'} {name}: {text}", flush=True)
    return not err


def all_actions():
    """每种动作各一次。在 course 场景南侧的空地（y = -3.5）上进行。"""
    from robot_agent.controller import MOTIONS, POSES, PUNCHES, STYLES
    demo = [d for d in DEMO if d[0] in ("play_motion", "neutral")][:5]  # 挥手、鞠躬、深蹲
    yield "walk_to", {"x": 1, "y": -3.5, "face_deg": 0}
    yield from demo
    for posture in ({"height": 0.3}, {"height": 0.74, "lean_forward": 45}, {"lean_forward": 0, "lean_left": 14},
                    {"lean_left": 0, "twist_left": 50}, {"twist_left": -50}):
        yield "set_posture", posture
    yield "neutral", {}
    yield "move_joints", {"joints": {"left_shoulder_roll": 80, "right_shoulder_roll": -80,
                                     "left_elbow": 85, "right_elbow": 85}}
    yield "neutral", {}
    for hand, left in (("left", 0.2), ("right", -0.2)):
        yield "reach", {"hand": hand, "forward": 0.35, "left": left, "up": 1.0}
    yield "neutral", {}
    yield "move_velocity", {"forward": 0.6, "turn_left": 60, "seconds": 6}
    yield "move_velocity", {"forward": -0.4, "seconds": 2}
    yield "move_velocity", {"left": 0.4, "seconds": 2}
    yield "turn", {"degrees": 360}
    yield "walk_to", {"x": 1, "y": -3.5}
    for i, style in enumerate(STYLES):
        yield "walk_to", {"x": 1 if i % 2 else 5, "y": -3.5, "style": style}
    yield "walk_to", {"x": 2, "y": -3.5, "face_deg": 0}
    for kind in PUNCHES:
        yield "punch", {"kind": kind, "seconds": 3}
    for pose in POSES:
        yield "hold_pose", {"pose": pose}
        yield "wait", {"seconds": 1.5}
    for action in MOTIONS:
        yield "walk_to", {"x": 1, "y": -3.5, "face_deg": 0}
        yield "perform", {"action": action}
    yield "walk_to", {"x": 15.5, "y": -0.8}  # 最后走一趟赛道
    yield "walk_to", {"x": 0, "y": 0, "style": "run", "face_deg": 0}


def run_all():
    steps, failed = list(all_actions()), []
    for i, (name, args) in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {json.dumps(args, ensure_ascii=False)[:90]}", flush=True)
        if not send(name, args):
            failed.append((name, args))
            send("get_up", {})  # 没摔倒时不做任何事
    print(f"完成：{len(steps) - len(failed)}/{len(steps)} 成功")
    for f in failed:
        print("未成功：", *f)
    return 1 if failed else 0


def parse(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    try:
        if sys.argv[1] == "--demo":
            return 0 if all([send(n, a) for n, a in DEMO]) else 1
        if sys.argv[1] == "--all":
            return run_all()
        args = {k: parse(v) for k, v in (p.split("=", 1) for p in sys.argv[2:])}
        return 0 if send(sys.argv[1], args) else 1
    except (FileNotFoundError, ConnectionError) as e:
        print(f"连不上机器人窗口，请先运行 run.py --listen（{e}）")
        return 1


if __name__ == "__main__":
    sys.exit(main())
