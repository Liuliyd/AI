#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZapSwap 虚拟摄像头推流输出 (OBS / v4l2loopback 集成)
===================================================
将 ZapSwap 实时替换后的视频流直接写入本地虚拟摄像头设备，
使其可以在 OBS Studio、Bilibili 直播姬、抖音直播伴侣、Discord、Zoom 等软件中作为普通摄像头直接选取使用！

前置依赖:
    Linux:
        sudo apt install v4l2loopback-dkms
        sudo modprobe v4l2loopback devices=1 video_nr=20 card_label="ZapSwap Camera" exclusive_caps=1
    Windows / macOS:
        安装 pyvirtualcam (内置 OBS 虚拟摄像头支持):
        pip install pyvirtualcam

用法:
    python client/virtual_cam.py --host http://127.0.0.1:8000 --cam 0 --device /dev/video20
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time

import cv2
import numpy as np

try:
    import websockets
except ImportError:
    print("缺 websockets: pip install websockets", file=sys.stderr)
    sys.exit(1)

try:
    import pyvirtualcam
except ImportError:
    pyvirtualcam = None


def decode_jpg(b64):
    if not b64:
        return None
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def encode_jpg(img, q=80):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


async def run_vcam(args):
    if pyvirtualcam is None:
        print("错误: 缺少 pyvirtualcam 库，请执行: pip install pyvirtualcam", file=sys.stderr)
        sys.exit(1)

    host = args.host.rstrip("/")
    ws_url = ("wss://" if host.startswith("https://") else "ws://") + host.split("://")[-1] + "/ws"

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print(f"无法打开物理摄像头: {args.cam}", file=sys.stderr)
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("=" * 60)
    print("  ZapSwap 虚拟摄像头推流中...")
    print(f"  输入分辨率: {w}x{h}")
    print(f"  连接服务端: {ws_url}")
    print("=" * 60)

    try:
        # 启动虚拟摄像头设备
        vcam_kwargs = {"width": w, "height": h, "fps": 30, "fmt": pyvirtualcam.PixelFormat.BGR}
        if args.device:
            vcam_kwargs["device"] = args.device

        with pyvirtualcam.Camera(**vcam_kwargs) as cam:
            print(f"虚拟摄像头已就绪: {cam.device}")

            async with websockets.connect(ws_url, max_size=None) as ws:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        await asyncio.sleep(0.01)
                        continue

                    # 推送原始帧给服务端
                    await ws.send(json.dumps({"frame": encode_jpg(frame, 80)}))
                    resp = await ws.recv()

                    try:
                        out_b64 = json.loads(resp).get("frame", "")
                        out = decode_jpg(out_b64)
                    except Exception:
                        out = frame

                    if out is not None:
                        if out.shape[:2] != (h, w):
                            out = cv2.resize(out, (w, h))
                        cam.send(out)
                        cam.sleep_until_next_frame()

    except KeyboardInterrupt:
        print("\n虚拟摄像头推流已停止")
    except Exception as e:
        print("虚拟摄像头运行异常:", e)
    finally:
        cap.release()


def main():
    ap = argparse.ArgumentParser(description="ZapSwap 虚拟摄像头推流输出")
    ap.add_argument("--host", default="http://127.0.0.1:8000", help="ZapSwap 服务端地址")
    ap.add_argument("--cam", type=int, default=0, help="输入物理摄像头索引")
    ap.add_argument("--device", default="", help="虚拟摄像头设备路径 (如 Linux /dev/video20)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()
    asyncio.run(run_vcam(args))


if __name__ == "__main__":
    main()
