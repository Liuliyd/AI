#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZapSwap 服务端
==============
FastAPI + WebSocket，提供视频与音频变声一体化流式处理服务：

接口:
    GET  /            Web 控制台 / 健康检查
    GET  /status      状态、显存、视频/音频帧率与延迟
    POST /reference   上传参考图（热切换目标形象）
    POST /config      热调视频生成参数
    GET  /audio/status 音频/变声引擎状态
    POST /audio/config 热调变声参数（音高/降噪/干湿比）
    GET  /api/v1/presets 预设方案列表
    POST /api/v1/preset/{name} 载入预设
    WS   /ws          视频流 WebSocket
    WS   /ws/audio    音频流 WebSocket
    WS   /ws/stream   复合音视频流 WebSocket

启动:
    python server/app.py            # 默认 0.0.0.0:8000
    PORT=8080 python server/app.py
"""
from __future__ import annotations

import os
import sys
import json
import time
import base64
import asyncio
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import BodySwapPipeline, Config  # noqa: E402
from rvc_pipeline import AudioRvcPipeline, AudioConfig  # noqa: E402

PORT = int(os.environ.get("PORT", "8000"))
PIPELINE: BodySwapPipeline | None = None
AUDIO_PIPELINE: AudioRvcPipeline | None = None

ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT_DIR / "web"
CONFIGS_DIR = ROOT_DIR / "configs"

app = FastAPI(title="ZapSwap", description="Real-time Person Replacement & Voice Conversion")


def log(*a):
    print("[app]", *a, flush=True)


def _decode_jpeg_b64(b64: str) -> np.ndarray | None:
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    try:
        raw = base64.b64decode(b64)
    except Exception:
        return None
    arr = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _encode_jpeg_b64(img: np.ndarray, q: int = 82) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode()


# ---------------- HTTP 路由 ----------------
@app.get("/")
def root(request: Request):
    accept = request.headers.get("accept", "")
    index_file = WEB_DIR / "index.html"
    if "text/html" in accept and index_file.exists():
        return FileResponse(index_file)
    return {
        "service": "zapswap",
        "version": "2.0",
        "ok": True,
        "ui": "/ui",
        "ws_video": "/ws",
        "ws_audio": "/ws/audio",
        "ws_stream": "/ws/stream",
        "status": "/status",
    }


@app.get("/ui")
def ui():
    index_file = WEB_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return HTMLResponse("<h2>Web UI 尚未创建</h2>", status_code=404)


@app.get("/status")
def status():
    d = {}
    if PIPELINE is not None:
        d = PIPELINE.info()
        d["ok"] = d.get("ready", False)
    else:
        d = {"ok": False, "error": "video pipeline not initialized"}

    if AUDIO_PIPELINE is not None:
        d["audio"] = AUDIO_PIPELINE.info()
    return d


@app.post("/reference")
async def set_reference(payload: dict):
    if PIPELINE is None:
        return JSONResponse({"ok": False, "error": "not ready"}, 503)
    b64 = payload.get("image", "")
    if not b64:
        return JSONResponse({"ok": False, "error": "no image"}, 400)
    img = _decode_jpeg_b64(b64)
    if img is None:
        return JSONResponse({"ok": False, "error": "decode failed"}, 400)
    PIPELINE.set_reference(img)
    return {"ok": True, "shape": list(img.shape)}


@app.post("/config")
async def set_config(payload: dict):
    """热调视频参数: {"steps":4,"strength":0.55,"temporal_smooth":0.35,...}"""
    if PIPELINE is None:
        return JSONResponse({"ok": False, "error": "not ready"}, 503)
    cfg = PIPELINE.cfg
    for k, v in payload.items():
        if hasattr(cfg, k):
            try:
                setattr(cfg, k, type(getattr(cfg, k))(v))
            except Exception:
                pass
    return {"ok": True, "config": cfg.__dict__}


# ---------------- 音频控制路由 ----------------
@app.get("/audio/status")
def audio_status():
    if AUDIO_PIPELINE is None:
        return {"ok": False, "error": "audio pipeline not initialized"}
    return {"ok": True, "info": AUDIO_PIPELINE.info()}


@app.post("/audio/config")
async def set_audio_config(payload: dict):
    """热调变声参数: {"pitch_shift": 4.0, "dry_wet": 1.0, "noise_gate_db": -45.0, "enabled": true}"""
    if AUDIO_PIPELINE is None:
        return JSONResponse({"ok": False, "error": "audio pipeline not initialized"}, 503)
    AUDIO_PIPELINE.set_config(**payload)
    return {"ok": True, "audio": AUDIO_PIPELINE.info()}


# ---------------- 预设方案路由 ----------------
@app.get("/api/v1/presets")
def get_presets():
    preset_file = CONFIGS_DIR / "presets.json"
    if preset_file.exists():
        try:
            with open(preset_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            return JSONResponse({"ok": False, "error": str(e)}, 500)
    return {"presets": {}}


@app.post("/api/v1/preset/{name}")
async def apply_preset(name: str):
    preset_file = CONFIGS_DIR / "presets.json"
    if not preset_file.exists():
        return JSONResponse({"ok": False, "error": "preset file not found"}, 404)
    try:
        with open(preset_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        presets = data.get("presets", {})
        if name not in presets:
            return JSONResponse({"ok": False, "error": f"preset {name} not found"}, 404)
        p = presets[name]
        # 更新图像管线
        if PIPELINE is not None:
            cfg = PIPELINE.cfg
            cfg.preset_name = name
            for k in ("width", "height", "steps", "strength", "guidance", "prompt", "negative", "temporal_smooth", "color_transfer"):
                if k in p and hasattr(cfg, k):
                    setattr(cfg, k, p[k])
        # 更新变声管线
        if AUDIO_PIPELINE is not None and "audio_pitch" in p:
            AUDIO_PIPELINE.set_pitch(p["audio_pitch"])
        return {"ok": True, "preset": p}
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, 500)


# ---------------- WebSocket 视频流 ----------------
@app.websocket("/ws")
async def ws_video_stream(ws: WebSocket):
    await ws.accept()
    log("video client connected")
    loop = asyncio.get_event_loop()
    try:
        while True:
            msg = await ws.receive_text()
            if not msg:
                continue
            try:
                data = json.loads(msg)
            except Exception:
                data = {"frame": msg}

            b64 = data.get("frame")
            if not b64:
                await ws.send_text(json.dumps({"ok": False, "error": "no frame"}))
                continue

            img = _decode_jpeg_b64(b64)
            if img is None:
                await ws.send_text(json.dumps({"ok": False, "error": "decode failed"}))
                continue

            out = await loop.run_in_executor(None, PIPELINE.process, img) if PIPELINE else img
            q = PIPELINE.cfg.jpeg_quality if PIPELINE else 82
            payload = json.dumps({"frame": _encode_jpeg_b64(out, q)})
            await ws.send_text(payload)
    except WebSocketDisconnect:
        log("video client disconnected")
    except Exception as e:
        log("video ws error:", type(e).__name__, str(e)[:150])


# ---------------- WebSocket 音频流 ----------------
@app.websocket("/ws/audio")
async def ws_audio_stream(ws: WebSocket):
    await ws.accept()
    log("audio client connected")
    loop = asyncio.get_event_loop()
    try:
        while True:
            # 接收二进制 PCM float32 或 base64 音频
            msg = await ws.receive()
            if "bytes" in msg and msg["bytes"]:
                raw = msg["bytes"]
                chunk = np.frombuffer(raw, dtype=np.float32)
                processed = await loop.run_in_executor(None, AUDIO_PIPELINE.process_chunk, chunk) if AUDIO_PIPELINE else chunk
                await ws.send_bytes(processed.tobytes())
            elif "text" in msg and msg["text"]:
                data = json.loads(msg["text"])
                b64 = data.get("audio", "")
                if b64:
                    raw = base64.b64decode(b64)
                    chunk = np.frombuffer(raw, dtype=np.float32)
                    processed = await loop.run_in_executor(None, AUDIO_PIPELINE.process_chunk, chunk) if AUDIO_PIPELINE else chunk
                    out_b64 = base64.b64encode(processed.tobytes()).decode()
                    await ws.send_text(json.dumps({"audio": out_b64}))
    except WebSocketDisconnect:
        log("audio client disconnected")
    except Exception as e:
        log("audio ws error:", type(e).__name__, str(e)[:150])


# ---------------- WebSocket 复合音视频流 ----------------
@app.websocket("/ws/stream")
async def ws_composite_stream(ws: WebSocket):
    """复合流：单连接内同步传输音视频帧"""
    await ws.accept()
    log("composite stream client connected")
    loop = asyncio.get_event_loop()
    try:
        while True:
            msg = await ws.receive_text()
            if not msg:
                continue
            data = json.loads(msg)
            res = {}

            # 处理视频帧
            b64_frame = data.get("frame")
            if b64_frame and PIPELINE is not None:
                img = _decode_jpeg_b64(b64_frame)
                if img is not None:
                    out = await loop.run_in_executor(None, PIPELINE.process, img)
                    res["frame"] = _encode_jpeg_b64(out, PIPELINE.cfg.jpeg_quality)

            # 处理音频块
            b64_audio = data.get("audio")
            if b64_audio and AUDIO_PIPELINE is not None:
                raw_audio = base64.b64decode(b64_audio)
                chunk = np.frombuffer(raw_audio, dtype=np.float32)
                processed = await loop.run_in_executor(None, AUDIO_PIPELINE.process_chunk, chunk)
                res["audio"] = base64.b64encode(processed.tobytes()).decode()

            await ws.send_text(json.dumps(res))
    except WebSocketDisconnect:
        log("composite stream client disconnected")
    except Exception as e:
        log("composite ws error:", type(e).__name__, str(e)[:150])


# ---------------- 服务初始化与启动 ----------------
def main():
    global PIPELINE, AUDIO_PIPELINE
    cfg = Config()
    log("视频配置: %dx%d steps=%d strength=%.2f smooth=%.2f" % (
        cfg.width, cfg.height, cfg.steps, cfg.strength, cfg.temporal_smooth))

    PIPELINE = BodySwapPipeline(cfg)
    PIPELINE.load()

    audio_cfg = AudioConfig()
    log("音频配置: %dHz pitch=%.1f dry_wet=%.1f" % (
        audio_cfg.sample_rate, audio_cfg.pitch_shift, audio_cfg.dry_wet))
    AUDIO_PIPELINE = AudioRvcPipeline(audio_cfg)

    log("服务监听 0.0.0.0:%d" % PORT)
    log("Web 控制台访问: http://0.0.0.0:%d/" % PORT)
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
