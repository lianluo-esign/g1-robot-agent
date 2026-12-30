#!/usr/bin/env bash
# 下载 GR00T-WholeBodyControl 中用到的 LFS 文件并校验 SHA-256（无需安装 git-lfs）
set -euo pipefail
cd "$(dirname "$0")/GR00T-WholeBodyControl"
base=https://media.githubusercontent.com/media/NVlabs/GR00T-WholeBodyControl/$(git rev-parse HEAD)
for f in decoupled_wbc/sim2mujoco/resources/robots/g1/policy/*.onnx \
         gear_sonic_deploy/reference/example/*/{joint_pos,body_pos,body_quat}.csv; do
  head -c 40 "$f" | grep -aq '^version https://git-lfs' || continue
  want=$(grep -oP 'sha256:\K\w+' "$f")
  curl -sSfL --retry 3 -o "$f.tmp" "$base/$f"
  [ "$(sha256sum "$f.tmp" | cut -d' ' -f1)" = "$want" ] || { echo "校验失败：$f"; rm "$f.tmp"; exit 1; }
  mv "$f.tmp" "$f"
done
echo "LFS 文件就绪"
