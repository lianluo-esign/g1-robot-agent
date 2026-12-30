#!/usr/bin/env bash
# 基本动作演示：转身、行走、边走边挥手、侧移、后退、弧线
cd "$(dirname "$0")"; S=".venv/bin/python send.py"
$S turn degrees=-90; $S turn degrees=180; $S turn degrees=-180; $S turn degrees=360
$S walk_to x=0 y=-3.5; $S walk_to x=6 y=-3.5 wait=false
$S play_motion 'keyframes=[{"joints":{"right_shoulder_pitch":-120,"right_shoulder_roll":-25,"right_elbow":20},"seconds":0.9},{"joints":{"right_shoulder_yaw":30},"seconds":0.4},{"joints":{"right_shoulder_yaw":-30},"seconds":0.4},{"joints":{"right_shoulder_yaw":30},"seconds":0.4},{"joints":{"right_shoulder_yaw":0},"seconds":0.4}]'
$S neutral; $S wait
$S move_velocity left=0.4 seconds=3; $S move_velocity forward=-0.5 seconds=3; $S move_velocity forward=0.6 turn_left=45 seconds=8
$S walk_to x=2 y=-3.5; $S walk_to x=0 y=0 face_deg=0
