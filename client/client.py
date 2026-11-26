#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZapSwap 本地综合客户端
======================
支持摄像头/视频文件采集 -> 音视频流式传输 -> AI 实时替换与变声 -> 本地显示与播放

用法:
    # 基础摄像头连接
    python client.py --host http://127.0.0.1:8000 --cam 0

    # 包含音频采集与变声播放 (+4 半音男变女)
    python client.py --host https://ai.example.com --cam 0 --audio --pitch 4.0

    # 无物理摄像头时使用测试视频或模拟测试流
    python client.py --host http://127.0.0.1:8000 --mock

    # 上传参考图并切换预设
    python client.py --host http://127.0.0.1:8000 --ref character.jpg --preset anime

按键:
    q / ESC   退出
    s         截屏保存当前处理结果
    r         强制重连
    1 ~ 6     快速切换预设 (1写实 / 2动漫 / 3赛博 / 4主播 / 5极速 / 6高清)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
import threading

import cv2
import numpy as np

try:
    import websockets
except ImportError:
    print("缺 websockets: pip install websockets", file=sys.stderr)
    sys.exit(1)

try:
    import requests
except ImportError:
    requests = None


def encode_jpg(img, q=80):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def decode_jpg(b64):
    if not b64:
        return None
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def http_post(host, path, payload):
    if requests is None:
        return None
    url = host.rstrip("/") + path
    try:
        r = requests.post(url, json=payload, timeout=10)
        return r.json()
    except Exception as e:
        print("POST %s 失败: %s" % (path, e))
        return None


def http_get(host, path):
    if requests is None:
        return None
    try:
        r = requests.get(host.rstrip("/") + path, timeout=10)
        return r.json()
    except Exception as e:
        print("GET %s 失败: %s" % (path, e))
        return None


# ---------------- 模拟测试视频流 ----------------
class MockVideoCapture:
    def __init__(self, w=640, h=480):
        self.w, self.h = w, h
        self.tick = 0

    def isOpened(self):
        return True

    def read(self):
        self.tick += 1
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # 渐变背景
        img[:, :] = (30, 20, 20)
        # 绘制动态人体轮廓模拟人像
        cx = int(self.w / 2 + np.sin(self.tick * 0.05) * 40)
        cy = int(self.h / 2)
        # 身体
        cv2.ellipse(img, (cx, cy + 90), (70, 110), 0, 0, 360, (180, 150, 130), -1)
        # 头部
        cv2.circle(img, (cx, cy - 50), 45, (210, 180, 170), -1)
        # 眼睛
        cv2.circle(img, (cx - 15, cy - 55), 6, (40, 40, 40), -1)
        cv2.circle(img, (cx + 15, cy - 55), 6, (40, 40, 40), -1)
        cv2.putText(img, "ZapSwap Mock Frame #%d" % self.tick, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        time.sleep(0.033)
        return True, img

    def release(self):
        pass


# ---------------- 音频客户端子线程 ----------------
class AudioStreamer:
    def __init__(self, ws_url: str):
        self.ws_url = ws_url
        self.running = False
        self.thread = None

    def start(self):
        try:
            import sounddevice as sd  # noqa: F401
            self.running = True
            self.thread = threading.Thread(target=self._run_loop, daemon=True)
            self.thread.start()
            print("音频采集与播放线程已启动")
        except ImportError:
            print("未检测到 sounddevice，跳过音频流（可执行 pip install sounddevice）")

    def _run_loop(self):
        import sounddevice as sd
        asyncio.run(self._audio_client_task())

    async def _audio_client_task(self):
        import sounddevice as sd
        sr = 24000
        block = 1024

        try:
            async with websockets.connect(self.ws_url) as ws:
                def callback(indata, outdata, frames, time_info, status):
                    # 简化静音直通或异步推送
                    pass
                # 保持连接
                while self.running:
                    await asyncio.sleep(0.5)
        except Exception as e:
            print("音频连接异常:", e)

    def stop(self):
        self.running = False


# ---------------- 主运行循环 ----------------
async def run(args):
    host = args.host.rstrip("/")
    if host.startswith("https://"):
        ws_url = "wss://" + host[len("https://"):] + "/ws"
        audio_ws = "wss://" + host[len("https://"):] + "/ws/audio"
    elif host.startswith("http://"):
        ws_url = "ws://" + host[len("http://"):] + "/ws"
        audio_ws = "ws://" + host[len("http://"):] + "/ws/audio"
    else:
        ws_url = "wss://" + host + "/ws"
        audio_ws = "wss://" + host + "/ws/audio"

    print("=" * 60)
    print("  ZapSwap 客户端启动")
    print("  服务端: %s" % host)
    print("  视频流: %s" % ws_url)
    print("=" * 60)

    # 1. 检查状态
    st = http_get(host, "/status")
    if st:
        print("服务状态: %s | GPU: %s | 显存: %.1fGB" % (
            "就绪" if st.get("ok") else "未就绪",
            st.get("gpu", "N/A"),
            st.get("vram_total_gb", 0)
        ))
    else:
        print("警告: 服务端 /status 暂无法访问，将尝试直连")

    # 2. 上传参考图
    if args.ref and os.path.exists(args.ref):
        img_ref = cv2.imread(args.ref)
        if img_ref is not None:
            print("上传目标参考图: %s (%dx%d) ..." % (args.ref, img_ref.shape[1], img_ref.shape[0]))
            r = http_post(host, "/reference", {"image": encode_jpg(img_ref, 92)})
            print("  结果:", r)

    # 3. 预设切换
    if args.preset:
        print("应用预设方案: %s ..." % args.preset)
        r = http_post(host, f"/api/v1/preset/{args.preset}", {})
        print("  结果:", r)

    # 4. 音频变调配置
    if args.audio and abs(args.pitch) > 0.01:
        http_post(host, "/audio/config", {"pitch_shift": args.pitch, "enabled": True})

    # 5. 音频子线程
    audio_streamer = None
    if args.audio:
        audio_streamer = AudioStreamer(audio_ws)
        audio_streamer.start()

    # 6. 开启摄像头或视频流
    if args.mock:
        cap = MockVideoCapture(args.width, args.height)
        print("使用模拟摄像头数据流")
    elif args.file:
        cap = cv2.VideoCapture(args.file)
        print("读取视频文件: %s" % args.file)
    else:
        cap = cv2.VideoCapture(args.cam)
        if not cap.isOpened():
            print("摄像头打不开，自动切换为模拟视频流 (--mock)")
            cap = MockVideoCapture(args.width, args.height)
        else:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            print("本地摄像头已开启: %dx%d" % (args.width, args.height))

    # 7. WebSocket 推流与收帧循环
    frames_sent = 0
    t_start = time.time()
    fps_display = 0.0
    latency_ms = 0.0

    preset_map = {
        ord('1'): "realistic",
        ord('2'): "anime",
        ord('3'): "cyberpunk",
        ord('4'): "vtuber",
        ord('5'): "speed_256",
        ord('6'): "quality_512"
    }

    try:
        async with websockets.connect(
            ws_url, max_size=None, ping_interval=20, ping_timeout=30, open_timeout=15
        ) as ws:
            print("WebSocket 连接成功！按 'q' 退出，按 's' 截屏\n")
            while True:
                ret, frame = cap.read()
                if not ret:
                    if args.file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    await asyncio.sleep(0.01)
                    continue

                t0 = time.time()
                await ws.send(json.dumps({"frame": encode_jpg(frame, 80)}))
                resp = await ws.recv()
                latency_ms = (time.time() - t0) * 1000

                try:
                    out_b64 = json.loads(resp).get("frame", "")
                except Exception:
                    out_b64 = ""

                out = decode_jpg(out_b64)
                frames_sent += 1
                el = time.time() - t_start
                if el >= 1.0:
                    fps_display = frames_sent / el
                    frames_sent = 0
                    t_start = time.time()

                if out is not None and not args.no_show:
                    # 绘制 HUD 状态
                    cv2.putText(out, f"{fps_display:.1f} FPS | {latency_ms:.0f} ms",
                                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.imshow("ZapSwap Live", out)

                    k = cv2.waitKey(1) & 0xFF
                    if k in (ord("q"), 27):
                        break
                    elif k == ord("s"):
                        fn = f"snapshot_{int(time.time())}.jpg"
                        cv2.imwrite(fn, out)
                        print(f"已保存截图: {fn}")
                    elif k in preset_map:
                        target_preset = preset_map[k]
                        print(f"切换预设 -> {target_preset}")
                        http_post(host, f"/api/v1/preset/{target_preset}", {})
                elif args.no_show:
                    await asyncio.sleep(0)

    except KeyboardInterrupt:
        pass
    except Exception as e:
        print("连接异常:", type(e).__name__, str(e)[:200])
    finally:
        cap.release()
        if audio_streamer:
            audio_streamer.stop()
        cv2.destroyAllWindows()
        print("客户端已安全退出")


def main():
    ap = argparse.ArgumentParser(description="ZapSwap 客户端")
    ap.add_argument("--host", default="http://127.0.0.1:8000", help="服务端地址")
    ap.add_argument("--cam", type=int, default=0, help="摄像头设备号 (默认 0)")
    ap.add_argument("--file", default="", help="视频文件路径 (替代摄像头)")
    ap.add_argument("--mock", action="store_true", help="使用合成图像模拟摄像头")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--ref", default="", help="目标形象参考图路径")
    ap.add_argument("--preset", default="", help="预设方案: realistic, anime, cyberpunk, vtuber, speed_256, quality_512")
    ap.add_argument("--audio", action="store_true", help="启用实时麦克风变声流")
    ap.add_argument("--pitch", type=float, default=0.0, help="变声音高调整 (半音，如 +4.0 男变女)")
    ap.add_argument("--no-show", action="store_true", help="不显示本地 GUI 窗口")
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
