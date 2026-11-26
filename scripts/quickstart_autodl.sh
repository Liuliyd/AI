#!/bin/bash
# ============================================================
# AutoDL 云 GPU 平台 5 分钟极速部署脚本
#
# 针对 AutoDL 平台特点优化：
#   1. 数据存储到数据盘 /root/autodl-tmp/，关机不丢失模型
#   2. 自动配置学术资源加速学术镜像源
#   3. 自动检测并跳过平台已有 PyTorch 镜像，免重复下载
# ============================================================
set -e

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
ok()   { echo -e "${GREEN}[OK]${NC} $*"; }
warn() { echo -e "${YELLOW}[!]${NC} $*"; }
err()  { echo -e "${RED}[X]${NC} $*"; }

echo "============================================================"
echo "  ZapSwap — AutoDL 专属极速部署"
echo "============================================================"

# AutoDL 数据盘检测
if [ -d "/root/autodl-tmp" ]; then
    ok "检测到 AutoDL 数据盘: /root/autodl-tmp"
    export DATA_DIR="/root/autodl-tmp"
else
    warn "未检测到 /root/autodl-tmp，将使用 /data"
    export DATA_DIR="/data"
fi

export ENV_PATH="${DATA_DIR}/env/py312"
export MODEL_DIR="${DATA_DIR}/models"
export HF_HOME="${DATA_DIR}/hf"
export HF_ENDPOINT="https://hf-mirror.com"

mkdir -p "$DATA_DIR" "$MODEL_DIR" "$HF_HOME"

# 开启 AutoDL 学术加速（如可用）
if [ -f "/etc/network_turbo" ]; then
    ok "开启 AutoDL 学术加速通道..."
    source /etc/network_turbo || true
fi

# 检查当前卡算力
if command -v nvidia-smi >/dev/null 2>&1; then
    CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    echo "  GPU: $GPU_NAME (sm_$CC)"
    if [ "$(echo "$CC < 8.0" | bc 2>/dev/null || echo 0)" -eq 1 ]; then
        warn "当前卡算力低于 8.0 (如 T4/V100/2080Ti)，可能达不到 15+ FPS 实时帧率！建议选择 3090/4090。"
    fi
fi

# 执行标准部署
cd "$(dirname "$0")/.."
bash deploy.sh

ok "AutoDL 环境部署完毕！"
echo ""
echo "启动服务："
echo "  bash scripts/99_start.sh"
echo ""
echo "在 AutoDL 控制台开启「自定义服务」或使用 Cloudflare 隧道公网访问 Web UI："
echo "  CF_TOKEN=<你的Token> bash scripts/98_tunnel.sh"
echo "============================================================"
