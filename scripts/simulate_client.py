#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZapSwap 模拟压力测试与延迟评估工具
==================================
无需摄像头与物理显示屏，向服务端发送合成测试视频帧与音频数据，
精准统计并输出端到端延迟分布 (P50 / P90 / P99)、实际吞吐 FPS 与抖动情况。

用法:
    python scripts/simulate_client.py --host http://127.0.0.1:8000 --frames 100 --target-fps 25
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


def generate_mock_frame(idx: int, w=384, h=384) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (35, 25, 25)
    cx = int(w / 2 + np.sin(idx * 0.1) * 30)
    cy = int(h / 2)
    # 人像剪影
    cv2.ellipse(img, (cx, cy + 70), (50, 90), 0, 0, 360, (180, 150, 140), -1)
    cv2.circle(img, (cx, cy - 40), 35, (210, 180, 170), -1)
    cv2.putText(img, f"Bench #{idx}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return img


def encode_jpg(img: np.ndarray, q=80) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


async def run_benchmark(args):
    host = args.host.rstrip("/")
    ws_url = ("wss://" if host.startswith("https://") else "ws://") + host.split("://")[-1] + "/ws"

    print("=" * 64)
    print("  ZapSwap 自动化压测与延迟评估")
    print(f"  目标服务器: {ws_url}")
    print(f"  测试帧数: {args.frames} | 目标帧率: {args.target_fps} FPS | 分辨率: {args.width}x{args.height}")
    print("=" * 64)

    latencies = []
    t_start = time.time()
    interval = 1.0 / max(args.target_fps, 1)

    try:
        async with websockets.connect(ws_url, max_size=None, ping_timeout=20) as ws:
            print("连接成功，开始压测推流...")
            for i in range(args.frames):
                frame = generate_mock_frame(i, args.width, args.height)
                b64 = encode_jpg(frame)

                t0 = time.time()
                await ws.send(json.dumps({"frame": b64}))
                resp = await ws.recv()
                t1 = time.time()

                latency = (t1 - t0) * 1000
                latencies.append(latency)

                if (i + 1) % 20 == 0 or (i + 1) == args.frames:
                    print(f"进度: {i+1}/{args.frames} 帧 | 最新单帧延迟: {latency:.1f} ms | 当前均值: {np.mean(latencies):.1f} ms")

                elapsed = time.time() - t0
                if elapsed < interval:
                    await asyncio.sleep(interval - elapsed)

    except Exception as e:
        print("测试中断异常:", e)
        return

    total_time = time.time() - t_start
    actual_fps = len(latencies) / total_time if total_time > 0 else 0

    print("\n" + "=" * 64)
    print("               压测统计报告 (Benchmark Report)               ")
    print("=" * 64)
    print(f"  完成帧数:      {len(latencies)} / {args.frames}")
    print(f"  总耗时:        {total_time:.2f} s")
    print(f"  实际吞吐帧率:  {actual_fps:.2f} FPS")
    print(f"  平均延迟:      {np.mean(latencies):.1f} ms")
    print(f"  中位数 (P50):  {np.percentile(latencies, 50):.1f} ms")
    print(f"  90分位 (P90):  {np.percentile(latencies, 90):.1f} ms")
    print(f"  99分位 (P99):  {np.percentile(latencies, 99):.1f} ms")
    print(f"  最小 / 最大:   {np.min(latencies):.1f} ms / {np.max(latencies):.1f} ms")
    print("=" * 64)

    if actual_fps >= 20.0 and np.percentile(latencies, 90) <= 60.0:
        print("  评级: ★★★★★ 极致流畅！完全满足高质量实时直播要求。")
    elif actual_fps >= 14.0:
        print("  评级: ★★★★☆ 表现良好，满足日常实时互动要求。")
    else:
        print("  评级: ★★☆☆☆ 延迟较高，建议调小分辨率或更换 Ampere (sm_86) / Ada (sm_89) 显卡。")
    print("=" * 64)


def main():
    ap = argparse.ArgumentParser(description="ZapSwap 模拟压力测试工具")
    ap.add_argument("--host", default="http://127.0.0.1:8000", help="服务端地址")
    ap.add_argument("--frames", type=int, default=60, help="测试发送的总帧数")
    ap.add_argument("--target-fps", type=int, default=25, help="模拟发送帧率")
    ap.add_argument("--width", type=int, default=384, help="测试图像宽")
    ap.add_argument("--height", type=int, default=384, help="测试图像高")
    args = ap.parse_args()
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
