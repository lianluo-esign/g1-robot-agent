# G1 人形机器人仿真 + 大模型 agent

```
大模型（几秒一次决策）→ 技能 → 50Hz 动作策略和逆运动学 → 500Hz 关节 PD → MuJoCo
```

## 运行

```bash
.venv/bin/python run.py --demo                 # 预设动作，不需要大模型

# 常驻窗口 + 命令控制（不需要大模型）
.venv/bin/python run.py --listen --scene course --skin mecha
.venv/bin/python send.py walk_to x=9.5 y=0     # 另开一个终端
.venv/bin/python send.py perform action=macarena
.venv/bin/python send.py --all                 # 每种动作都做一遍（约 10 分钟，course 场景）
.venv/bin/python send.py interrupt             # 打断当前动作

# 闪避（arena 场景）
.venv/bin/python run.py --listen --scene arena --skin mecha
.venv/bin/python send.py enemy_attack count=6          # 炮塔随机开火，机甲自动闪避
.venv/bin/python send.py enemy_attack kind=slash       # shot 能量弹、sweep 低扫、slash 高扫
.venv/bin/python send.py evade kind=dodge direction=right
.venv/bin/python send.py auto_evade on=false           # 关掉自动闪避作对比

# 大模型对话
export ANTHROPIC_API_KEY=...                   # 使用网关时另设 ANTHROPIC_BASE_URL
.venv/bin/python run.py --scene forest         # “停”中断动作，“退出”结束
.venv/bin/python run.py --headless --record output/a.mp4 向前走两米
```

`ROBOT_MODEL` 可指定模型名，默认取 `ANTHROPIC_DEFAULT_OPUS_MODEL`，再默认 `claude-opus-5-6`。

| `--scene` | 内容 |
|---|---|
| `basic` | 平地，三个物体 |
| `forest` | 密集的柱子和箱子 |
| `maze` | 迷宫 |
| `slopes` | 11° 斜坡和平台 |
| `rough` | 起伏 8 厘米的碎石路 |
| `stairs` | 10 厘米台阶（走不了，用来验证绕行） |
| `course` | 综合赛道 |
| `arena` | 竞技场，有一座会开火的敌方炮塔 |

场景在 `robot_agent/world.py` 中定义，外观（`--skin default` 或 `mecha`）在 `robot_agent/skins.py` 中定义。

## 能做的动作

| 类型 | 技能 |
|---|---|
| 移动 | `walk_to`：自动规划路线避障；`style` 可选跑步、爬行、匍匐、潜行、僵尸步等 |
| 移动 | `move_velocity`（后退、侧移、弧线，不避障）、`turn` |
| 身体 | `set_posture`：下蹲、前倾、侧倾、扭转 |
| 姿势 | `hold_pose`：单膝跪、双膝跪、趴下、拳击预备 |
| 手臂 | `move_joints`、`reach` |
| 出拳 | `punch`：直拳、勾拳、组合拳 |
| 自编动作 | `play_motion`：手臂和身体的关键帧序列 |
| 整套表演 | `perform`：舞蹈、武术、踢腿、弓步、单腿跳等 12 种 |
| 闪避 | `evade`：喷射侧闪、跳跃、滑铲；`auto_evade`：自动闪避开关；`enemy_attack`：让炮塔开火 |
| 恢复 | `get_up`：摔倒后自己爬起来 |

普通步态下，行走和手臂动作可以同时进行（`wait=false`）。

## 重新安装

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cd third_party
git clone --depth 1 https://github.com/unitreerobotics/unitree_rl_gym.git
git clone --depth 1 https://github.com/ccrpRepo/RoboMimic_Deploy.git
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/NVlabs/GR00T-WholeBodyControl.git
./fetch_lfs.sh
mkdir -p GEAR-SONIC && cd GEAR-SONIC
for f in LICENSE model_encoder.onnx model_decoder.onnx planner_sonic.onnx; do
  curl -fLO https://huggingface.co/nvidia/GEAR-SONIC/resolve/main/$f
done
```

## 代码

| 文件 | 内容 |
|---|---|
| `robot_agent/whole_body.py` | 平衡/行走策略、武术等整套动作策略 |
| `robot_agent/sonic.py` | NVIDIA SONIC：动作规划器、全身跟踪、翻身 |
| `robot_agent/footsteps.py` | 落脚规划：原地转身、小范围挪步 |
| `robot_agent/world.py` | 场景、高度图、路径规划 |
| `robot_agent/evasion.py` | 喷射推进器，侧闪、跳跃、滑铲的参考动作 |
| `robot_agent/enemy.py` | 敌方炮塔、威胁预判、命中判定 |
| `robot_agent/skins.py` | 机器人外观 |
| `robot_agent/sim.py` | 仿真、关节控制、策略切换 |
| `robot_agent/controller.py` | 导航、姿态、手臂、爬起，动作和步态列表 |
| `robot_agent/runtime.py` | 实时循环、窗口、录像、线程通信 |
| `robot_agent/skills.py` | 提供给大模型的工具 |
| `robot_agent/agent.py` | 大模型循环和系统提示词 |

## 已知限制

- 台阶超过约 5 厘米会绊倒，规划时按障碍物处理。斜坡建议不超过 15°。
- 地图由仿真直接生成，且只在启动时扫描一次：不是用相机识别，也不能躲避移动的障碍物。
- 停在斜坡中间时位置不准，可能偏 0.6～0.9 米；平地和平台上约 5 厘米。
- 跑步、爬行等特殊步态转向较粗，在狭窄处偶尔会轻微擦碰。
- 侧闪、滑铲和移动中的跳跃靠虚拟推进器（水平推力上限 700 牛、升力上限 600 牛），真机 G1 没有这个装置；原地跳跃只用双腿。
- 自动闪避直接读取仿真中弹体的位置，不是用相机识别；一次只应对一发攻击。移动中连续闪避偶尔会摔倒。
- 不能坐下、翻跟头；手没有可动手指，不能抓取。

## 许可

本仓库自己的代码使用 MIT 许可证（见 `LICENSE`）。第三方代码和模型不包含在仓库中，需按上文自行下载，并遵守各自的许可：

- 平衡/行走策略和 SONIC：NVIDIA Open Model License（见其仓库 `LICENSE`）。
- 整套动作策略（RoboMimic_Deploy）：仓库没有许可证文件，公开发布或商用前需联系作者确认。
