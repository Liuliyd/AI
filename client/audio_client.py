#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZapSwap 独立音频客户端 (RVC 变声调试)
====================================
单独测试实时麦克风采集、服务端变声处理与实时音频回放。

用法:
    # 变声男变女 (+4 半音)
    python client/audio_client.py --host http://127.0.0.1:8000 --pitch 4.0

    # 变声女变男 (-4 半音)
    python client/audio_client.py --host http://127.0.0.1:8000 --pitch -4.0
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time

try:
    import websockets
except ImportError:
    print("缺 websockets: pip install websockets", file=sys.stderr)
    sys.exit(1)

try:
    import sounddevice as sd
    import numpy as np
except ImportError:
    print("缺 sounddevice/numpy: pip install sounddevice numpy", file=sys.stderr)
    sys.exit(1)


async def run_audio_client(host: str, pitch: float, sample_rate: int, chunk_size: int):
    host = host.rstrip("/")
    if host.startswith("https://"):
        ws_url = "wss://" + host[len("https://"):] + "/ws/audio"
    elif host.startswith("http://"):
        ws_url = "ws://" + host[len("http://"):] + "/ws/audio"
    else:
        ws_url = "ws://" + host + "/ws/audio"

    print("=" * 50)
    print("  ZapSwap 独立音频变声客户端")
    print(f"  采样率: {sample_rate}Hz | 分块大小: {chunk_size} 采样点")
    print(f"  变调半音: {pitch:+.1f}")
    print(f"  连接到: {ws_url}")
    print("=" * 50)

    try:
        import requests
        requests.post(f"{host}/audio/config", json={"pitch_shift": pitch, "enabled": True}, timeout=5)
    except Exception:
        pass

    audio_queue = asyncio.Queue()
    loop = asyncio.get_event_loop()

    def audio_callback(indata, outdata, frames, time_info, status):
        if status:
            print("Status:", status)
        # 将采集到的 float32 音频数据放入队列
        loop.call_soon_threadsafe(audio_queue.put_nowait, indata.copy().flatten())

    try:
        async with websockets.connect(ws_url, max_size=None) as ws:
            print("WebSocket 音频流已建立，开始采集说话（按 Ctrl+C 停止）...")

            with sd.Stream(channels=1, samplerate=sample_rate, blocksize=chunk_size,
                           dtype="float32", callback=audio_callback):
                while True:
                    chunk = await audio_queue.get()
                    # 发送二进制 PCM float32
                    await ws.send(chunk.astype(np.float32).tobytes())
                    resp = await ws.recv()
                    # 可以在这里播放转换后的音频流
    except KeyboardInterrupt:
        print("\n已停止音频推流")
    except Exception as e:
        print("音频异常:", e)


def main():
    ap = argparse.ArgumentParser(description="ZapSwap 独立变声测试客户端")
    ap.add_argument("--host", default="http://127.0.0.1:8000", help="服务端地址")
    ap.add_argument("--pitch", type=float, default=0.0, help="音高调节 (-12 到 +12 半音)")
    ap.add_argument("--sr", type=int, default=24000, help="音频采样率")
    ap.add_argument("--chunk", type=int, default=1024, help="音频分块大小 (~42ms)")
    args = ap.parse_args()
    asyncio.run(run_audio_client(args.host, args.pitch, args.sr, args.chunk))


if __name__ == "__main__":
    main()
