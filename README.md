# ZapSwap — 实时人物替换 + 变声（云 GPU 一键部署）

<div align="center">

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10%2Bcu128-red.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Diffusers](https://img.shields.io/badge/Diffusers-SD--Turbo-orange.svg)](https://github.com/huggingface/diffusers)
[![RVC Audio](https://img.shields.io/badge/Audio-RVC%20Realtime-green.svg)](docs/RVC_GUIDE.md)
[![Web Live](https://img.shields.io/badge/Web%20UI-Live%20Streaming-purple.svg)](docs/WEB_UI.md)
[![License MIT](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

**把真人音视频流实时替换成目标形象（写实 / 动漫 / 换装），保留动作与背景，同时叠加 RVC 实时变声。**

[⚡ 一键部署](#四一键部署) • [🌐 Web 控制台](#五web-控制台) • [🎙️ RVC 变声](#六rvc-实时变声) • [📹 虚拟摄像头推流](#七虚拟摄像头--直播推流) • [🎨 预设库](#八预设风格库) • [📊 性能实测](#一当前实测性能重要)

</div>

---

> 本仓库是从零搭建、踩完全部坑之后整理的可复现企业级版本。**换到新卡只需 `bash deploy.sh`，10~15 分钟即可完成全套音视频端到端部署。**

---

## 架构拓扑 (Architecture)

```mermaid
flowchart LR
    subgraph Input["输入采集"]
        A1[本地摄像头 / WebRTC / 视频]
        A2[麦克风拾音]
    end

    subgraph Server["ZapSwap 云端处理引擎"]
        direction TB
        subgraph VideoPipe["视频生成管线 (~35ms)"]
            V1["人体分割 (u2netp / RMBG)"] --> V2["姿态骨架提取 (OpenPose)"]
            V2 --> V3["参考图风格迁移 (Lab/IP-Adapter)"]
            V3 --> V4["SD-Turbo 图生图 (4步加速)"]
            V4 --> V5["时序自适应平滑 (抗闪烁)"]
            V5 --> V6["高斯羽化边缘融合"]
        end

        subgraph AudioPipe["音频变声管线 (<15ms)"]
            AU1["自适应降噪门限"] --> AU2["实时变调 (-12~+12半音)"]
            AU2 --> AU3["RVC 特征检索 / 音色转换"]
            AU3 --> AU4["干湿比混合与防爆音"]
        end
    end

    subgraph Output["实时推流输出"]
        O1["浏览器 Web 控制台 (Canvas)"]
        O2["OBS / 直播伴侣 (虚拟摄像头)"]
        O3["WebSocket 复合流客户端"]
    end

    A1 --> V1
    A2 --> AU1
    V6 --> O1 & O2 & O3
    AU4 --> O1 & O2 & O3
```

---

## 一、当前实测性能（重要）

不同显卡差异极大，**先看这张表再决定租什么卡**。

### SD-Turbo 512×512 / 4 步（纯生成，不含分割与合成）

| 显卡型号 | 架构代号 | 算力架构 | 单帧推理 | 实际帧率 | 评级与建议 |
|---|---|---|---|---|---|
| **RTX 4090 24G** | Ada Lovelace | sm_89 | **~35 ms** | **28 fps** | ✅ 极致实时流畅 (首选) |
| **RTX 4080 16G** | Ada Lovelace | sm_89 | **~45 ms** | **22 fps** | ✅ 极佳流畅体验 |
| **RTX 3090 24G** | Ampere | sm_86 | **~55 ms** | **18 fps** | ✅ 性价比最高推荐 |
| **RTX A5000 24G** | Ampere | sm_86 | **~60 ms** | **17 fps** | ✅ 稳定可用，显存充裕 |
| **RTX 4070 12G** | Ada Lovelace | sm_89 | ~75 ms | 13 fps | ⚠️ 偏慢，建议降分辨率 |
| **Quadro RTX 6000 24G** | Turing | **sm_75** | **233 ms** | **4.3 fps** | ❌ **不适合实时生成** |

### 完整管线端到端吞吐（分割 + 姿态 + 风格注入 + SD + 抗闪烁 + 变声合成）

| 显卡 | 512×512 (画质档) | 384×384 (标准档) | 256×256 (电竞极速档) |
|---|---|---|---|
| **RTX 4090** | 18~22 fps | **25 fps** | **30+ fps** |
| **RTX 3090** | 12~15 fps | **18 fps** | **22 fps** |
| **RTX 6000 (Turing)** | 2.5 fps | 3.5 fps | 5.0 fps |

> **关键规律**：CUDA 算力核心架构 `compute_cap` 决定一切。Ampere（sm_86）及以上架构才具备充分的 FP16 Tensor Core 实时加速能力。

---

## 二、租卡建议与镜像选择

```
优先     RTX 4090 24G          真·实时（25~30 FPS）
次选     RTX 3090 24G          性价比最高（18~22 FPS）
可用     RTX A5000 24G         显存足、兼容好
勉强     RTX 4070 / 4060Ti 16G 能跑但稍慢
避免     任何 sm_75 及更老的卡（如 T4 / V100 / RTX 2080Ti / RTX 6000）
```

**快速自检指令**：租之前运行：
```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
```
若 `compute_cap` 低于 `8.0` 请立即换卡。

---

## 三、环境要求

- **操作系统**：Ubuntu 22.04 / 24.04 LTS
- **Python 版本**：3.12（或 3.10 / 3.11）
- **CUDA 驱动**：CUDA 12.8（或 12.4+）
- **PyTorch**：2.10.0+cu128（通过国内阿里云镜像约 60 秒下完）

---

## 四、一键部署

### 方式 1：标准云服务器一键脚本 (推荐)

```bash
git clone https://github.com/Liuliyd/AI.git zapswap && cd zapswap
export HF_ENDPOINT=https://hf-mirror.com
bash deploy.sh
```

`deploy.sh` 全流程耗时约 10~15 分钟，自动执行：
1. **环境硬件检查**（GPU 架构、CUDA 版本、磁盘、Python 运行时）
2. **构建专属隔离 venv**（`/data/env/py312`）
3. **安装 PyTorch 2.10+cu128**（走阿里云内网/国内源镜像）
4. **补齐 NVIDIA CUDA 核心包**（libcusparseLt / cuDNN / NCCL / Triton）
5. **分步无冲突安装依赖**（防止 pip 解析陷入 ResolutionImpossible）
6. **加速下载模型权重**（走 ModelScope 极速下载 SD-Turbo 与 ControlNet）
7. **自动化性能基准测试**（输出当前卡真实推理 FPS 与延迟）

### 方式 2：AutoDL 平台专属极速上手 (5分钟)

```bash
git clone https://github.com/Liuliyd/AI.git zapswap && cd zapswap
bash scripts/quickstart_autodl.sh
```
> 自动将模型与依赖装入 `/root/autodl-tmp` 数据盘，关机保留数据，重启免重装。

### 方式 3：Docker 容器化一键拉起

```bash
# 启动容器
docker compose up -d

# 查看运行状态
docker compose logs -f
```

---

## 五、Web 控制台

ZapSwap 内置开箱即用的 WebRTC / WebSocket 现代化浏览器控制台，**无需本地安装 Python 或 OpenCV**：

1. 启动服务：
   ```bash
   bash scripts/99_start.sh
   ```
2. 浏览器打开：`http://<你的服务器IP>:8000/`
3. 功能概览：
   - 📷 **双路实时监看**：本地摄像头画面 vs AI 实时替换画面
   - 🖼️ **目标形象拖拽上传**：把心仪的参考照片直接拖入，毫秒级注入色彩与面部特征
   - 🎛️ **实时微调滑块**：重绘强度 (Strength)、抗闪烁平滑 (Temporal Smooth)、推理步数 (Steps)
   - 🎙️ **RVC 音调滑块**：-12 ~ +12 半音调节，男低音到女高音实时变换
   - 📸 **一键快照保存**：随时捕获高质量合成输出

详细说明见 [Web 控制台使用指南](docs/WEB_UI.md)。

---

## 六、RVC 实时变声

ZapSwap 内置完整的低延迟音频流变声管线：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `pitch_shift` | `0.0` | 音高半音调节：`+4.0` (男变女)，`-4.0` (女变男) |
| `dry_wet` | `1.0` | 干湿比混合：`1.0` 纯变声，`0.0` 原声 |
| `noise_gate_db` | `-45.0` | 动态降噪门限：过滤背景杂音与电流声 |

### 独立测试变声

```bash
# 麦克风变声男转女 (+4 半音)
python client/audio_client.py --host http://127.0.0.1:8000 --pitch 4.0
```

详细说明见 [RVC 变声指南](docs/RVC_GUIDE.md)。

---

## 七、虚拟摄像头 & 直播推流

将 ZapSwap 处理后的视频流输出为虚拟摄像头设备，在 **OBS Studio**、**Bilibili 直播姬**、**抖音直播伴侣**、**腾讯会议**、**Discord** 中作为普通摄像头直接选取：

```bash
# 推流到本地虚拟摄像头
python client/virtual_cam.py --host http://127.0.0.1:8000 --cam 0
```

详细配置指南见 [虚拟摄像头与直播集成指南](docs/VIRTUAL_CAM.md)。

---

## 八、预设风格库

系统内置多种经过精心调优的场景预设方案，支持一键切换：

| 预设标识 | 风格名称 | 分辨率 | 推荐步数 | 强度 | 特点与适用场景 |
|---|---|---|---|---|---|
| `realistic` | **写实真人** | 384×384 | 4 步 | 0.50 | 细腻皮肤质感、自然光影，适合日常真人视频置换 |
| `anime` | **二次元动漫** | 384×384 | 4 步 | 0.65 | 新海诚/立绘动漫风，清晰轮廓线条与鲜明色彩 |
| `cyberpunk` | **赛博朋克** | 384×384 | 4 步 | 0.60 | 霓虹光感、机能装备质感，科幻科技感拉满 |
| `vtuber` | **虚拟主播** | 384×384 | 3 步 | 0.58 | Live2D 皮套质感，高帧率直播专属 |
| `speed_256` | **极速电竞档** | 256×256 | 2 步 | 0.45 | 针对低配置或追求 25+ FPS 极致流畅 |
| `quality_512` | **高清画质档** | 512×512 | 4 步 | 0.55 | 适合 RTX 4090，细腻发丝与精致衣物褶皱 |

**切换预设接口**：
```bash
curl -X POST http://127.0.0.1:8000/api/v1/preset/anime
```

---

## 九、自动化压测与延迟评估

无需摄像头，直接对服务端进行压力测试，输出 P50/P90/P99 延迟报告：

```bash
python scripts/simulate_client.py --host http://127.0.0.1:8000 --frames 100 --target-fps 25
```

---

## 十、目录结构

```
zapswap/
├── deploy.sh                    # 一键极速部署总入口
├── Dockerfile                   # CUDA 12.8 容器化镜像构建
├── docker-compose.yml           # Docker 编排配置
├── requirements.txt             # 服务端完整依赖清单
├── requirements-client.txt      # 本地客户端轻量依赖清单
├── .env.example                 # 环境变量模版
├── configs/
│   └── presets.json             # 风格预设库 (写实/动漫/赛博/主播/极速/高清)
├── web/
│   └── index.html               # 现代化实时 Web 控制台 (Web Live)
├── server/
│   ├── app.py                   # FastAPI + WebSocket 复合音视频服务
│   ├── pipeline.py              # 图像管线 (分割/姿态/色彩引导/抗闪烁平滑/合成)
│   └── rvc_pipeline.py          # 音频管线 (降噪/变调/RVC模型/流式变声)
├── client/
│   ├── client.py                # 本地多功能音视频客户端
│   ├── audio_client.py          # 独立 RVC 变声调试客户端
│   └── virtual_cam.py           # OBS 虚拟摄像头推流适配器
├── scripts/
│   ├── 00_check.sh              # 硬件与环境健康检查
│   ├── 00b_venv.sh              # 虚拟环境初始化
│   ├── 01_torch.sh              # 阿里云源 PyTorch 极速安装
│   ├── 02_deps.sh               # 依赖分步安装 (防冲突)
│   ├── 03_models.sh             # ModelScope 模型极速直下
│   ├── 04_bench.sh              # 单卡基准测速
│   ├── 98_tunnel.sh             # Cloudflare 公网隧道
│   ├── 99_start.sh              # 服务端主启动脚本
│   ├── quickstart_autodl.sh     # AutoDL 云平台 5 分钟上手
│   └── simulate_client.py       # 自动化推流压测与延迟评估
├── tests/
│   ├── test_pipeline.py         # 图像与音频管线单元测试
│   └── test_server.py           # REST API 与路由集成测试
└── docs/
    ├── TROUBLESHOOTING.md       # 从零踩坑与避坑宝典
    ├── PERFORMANCE.md           # 各架构显卡实测性能横评
    ├── RVC_GUIDE.md             # RVC 实时变声与音频管线指南
    ├── WEB_UI.md                # Web 控制台详细操作指南
    ├── VIRTUAL_CAM.md           # 虚拟摄像头与直播集成指南
    └── CLOUD_DEPLOYMENT.md      # 云 GPU 多平台部署实战指南
```

---

## 十一、常见问题排查

遇到问题请第一时间查阅 [踩坑记录 (docs/TROUBLESHOOTING.md)](docs/TROUBLESHOOTING.md)。

快速诊断自检：
```bash
# 1) 查看 GPU 算力
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader

# 2) 检查 PyTorch 与 CUDA 连通性
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# 3) 检查服务运行状态
curl -s http://127.0.0.1:8000/status | python -m json.tool
```

---

## 开源协议

本项目采用 [MIT 协议](LICENSE) 开源。欢迎提交 Issue 与 Pull Request 共同完善！
