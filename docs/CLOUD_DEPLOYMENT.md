# 云 GPU 多平台部署实战指南

本项目针对国内与海外各大主流云算力租用平台进行了深度适配，整理了各平台的最佳实践。

---

## 一、平台推荐与显卡选型

| 平台 | 推荐显卡 | 参考时租 | 部署方式 | 推荐度 |
|---|---|---|---|---|
| **AutoDL** | RTX 4090 24G / RTX 3090 24G | ¥1.5 ~ ¥2.8/h | `scripts/quickstart_autodl.sh` | ★★★★★ (国内首选) |
| **恒源云** | RTX 3090 / A5000 24G | ¥1.8 ~ ¥2.5/h | `bash deploy.sh` | ★★★★☆ |
| **Vast.ai** | RTX 4090 / 4080 | $0.35 ~ $0.50/h | Docker / `deploy.sh` | ★★★★☆ (海外推荐) |
| **RunPod** | RTX 4090 Secure Cloud | $0.44 ~ $0.69/h | Docker 镜像一键启动 | ★★★★☆ |
| **阿里云/腾讯云** | GN7 (A10) / GN10X (A5000) | 包月/按量 | 原生 Ubuntu 22.04 | ★★★☆☆ (成本偏高) |

---

## 二、AutoDL 部署步骤 (5 分钟上手)

AutoDL 是国内使用最广的 GPU 租用平台，具有学术加速与关机保留数据盘的特点：

1. **租用实例**：
   - 镜像选择：`PyTorch 2.1.0` 或基础系统 `Ubuntu 22.04` + `Python 3.12`
   - 显卡：RTX 4090 或 RTX 3090

2. **登录控制台执行极速初始化**：
   ```bash
   git clone https://github.com/Liuliyd/AI.git zapswap && cd zapswap
   bash scripts/quickstart_autodl.sh
   ```
   > 脚本会自动将模型与环境存放在 `/root/autodl-tmp/` 数据盘，关机不会丢失！

3. **启动服务与公网访问**：
   ```bash
   bash scripts/99_start.sh
   ```
   - 方式 A：AutoDL 控制台「自定义服务」绑定 8000 端口；
   - 方式 B：使用 Cloudflare 隧道：`CF_TOKEN=<token> bash scripts/98_tunnel.sh`。

---

## 三、Docker 容器化部署

如果你使用 Kubernetes、Vast.ai 或自定义云服务器：

```bash
# 1. 构建镜像
docker build -t zapswap:v2 .

# 2. 挂载显卡与本地数据卷运行
docker run -d --gpus all \
  -p 8000:8000 \
  -v $(pwd)/data/models:/data/models \
  --name zapswap-app zapswap:v2

# 3. 查看日志
docker logs -f zapswap-app
```

使用 `docker-compose`：
```bash
docker compose up -d
```
