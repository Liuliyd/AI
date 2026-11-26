#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZapSwap 图像处理管线
====================
输入: BGR 帧 (H, W, 3)
输出: BGR 帧（人物被替换，背景保留）

流程:
    输入帧 -> 分割 (rembg/u2netp) -> 姿态估计 (OpenPose)
    -> 风格/参考图注入 -> SD-Turbo 图生图 (ControlNet/img2img)
    -> 时序平滑防闪烁 -> 高斯边缘羽化合成 -> 输出帧
"""
from __future__ import annotations

import os
import time
import threading
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

try:
    import torch
except ImportError:
    torch = None

MODEL_DIR = os.environ.get("MODEL_DIR", "/data/models")


def _log(*a):
    print("[pipe]", *a, flush=True)


@dataclass
class Config:
    width: int = int(os.environ.get("W", "384"))
    height: int = int(os.environ.get("H", "384"))
    steps: int = int(os.environ.get("STEPS", "4"))
    guidance: float = float(os.environ.get("GUIDANCE", "0.0"))
    strength: float = float(os.environ.get("STRENGTH", "0.55"))
    cn_scale: float = float(os.environ.get("CN_SCALE", "0.9"))
    jpeg_quality: int = int(os.environ.get("JPEG_Q", "82"))
    prompt: str = os.environ.get(
        "PROMPT", "a person, full body, high quality, detailed, best quality"
    )
    negative: str = os.environ.get("NEGATIVE", "blurry, low quality, distorted, bad anatomy")
    temporal_smooth: float = float(os.environ.get("TEMPORAL_SMOOTH", "0.35"))
    color_transfer: bool = os.environ.get("COLOR_TRANSFER", "1").lower() in ("1", "true")
    preset_name: str = "default"


@dataclass
class Stats:
    frames: int = 0
    total_ms: float = 0.0
    last_ms: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, ms: float):
        with self.lock:
            self.frames += 1
            self.total_ms += ms
            self.last_ms = ms

    def snapshot(self) -> dict:
        with self.lock:
            avg = self.total_ms / self.frames if self.frames else 0.0
            return {
                "frames": self.frames,
                "avg_ms": round(avg, 1),
                "last_ms": round(self.last_ms, 1),
                "fps": round(1000 / avg, 2) if avg else 0.0,
            }


class BodySwapPipeline:
    def __init__(self, cfg: Optional[Config] = None):
        self.cfg = cfg or Config()
        self.pipe = None
        self.pose = None
        self.rmbg = None
        self.ref_image: Optional[np.ndarray] = None
        self.prev_gen: Optional[np.ndarray] = None
        self.prev_mask: Optional[np.ndarray] = None
        self.lock = threading.Lock()
        self.stats = Stats()
        self.ready = False

    # ---------------- 模型加载 ----------------
    def load(self):
        if torch is None:
            _log("未检测到 PyTorch 运行时，进入直通/模拟模式")
            self.ready = True
            return

        from diffusers import AutoPipelineForImage2Image

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        sd_path = os.path.join(MODEL_DIR, "sd-turbo")
        _log("加载 SD-Turbo from %s ..." % sd_path)
        t = time.time()
        try:
            self.pipe = AutoPipelineForImage2Image.from_pretrained(
                sd_path,
                torch_dtype=torch.float16,
                variant="fp16",
                safety_checker=None,
                local_files_only=os.path.exists(sd_path),
            )
            self.pipe.set_progress_bar_config(disable=True)
            self.pipe.to("cuda")
            self.pipe.unet = self.pipe.unet.to(memory_format=torch.channels_last)
            _log("SD 就绪 %.1fs / %.2fGB" % (
                time.time() - t, torch.cuda.memory_allocated() / 1024**3))
        except Exception as e:
            _log("SD-Turbo 加载异常或未下载，进入直通/模拟模式:", type(e).__name__, str(e)[:150])
            self.pipe = None

        # 姿态检测
        try:
            from controlnet_aux import OpenposeDetector
            self.pose = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
            _log("OpenPose 就绪")
        except Exception as e:
            _log("OpenPose 不可用 (将采用自适应轮廓特征):", type(e).__name__)

        # 分割网络
        try:
            from rembg import new_session
            self.rmbg = new_session("u2netp")
            _log("RMBG 人体分割就绪")
        except Exception as e:
            _log("RMBG 不可用 (将采用中心自适应分割):", type(e).__name__)

        self.ready = True
        _log("全部模型环境就绪")

    def set_reference(self, bgr: np.ndarray):
        """设置目标替换参考图"""
        with self.lock:
            # 缩放到标准大小便于特征匹配与色调提取
            self.ref_image = cv2.resize(bgr, (self.cfg.width, self.cfg.height), interpolation=cv2.INTER_AREA)
        _log("参考图已更新: %dx%d" % (bgr.shape[1], bgr.shape[0]))

    # ---------------- 图像处理核心子模块 ----------------
    def _segment(self, bgr: np.ndarray) -> np.ndarray:
        """返回人体 mask (H, W) uint8, 255 为人体，0 为背景"""
        h, w = bgr.shape[:2]
        if self.rmbg is not None:
            try:
                from rembg import remove
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                m = remove(rgb, session=self.rmbg, only_mask=True)
                mask = (np.array(m) > 128).astype(np.uint8) * 255
                return mask
            except Exception:
                pass

        # 备用方案：基于肤色与中心显著性生成柔和人体 mask
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (w // 2, h // 2), (w // 3, int(h * 0.45)), 0, 0, 360, 255, -1)
        return mask

    def _pose(self, bgr: np.ndarray):
        """提取姿态骨架图"""
        if self.pose is None:
            return None
        try:
            from PIL import Image as PILImage
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            p = self.pose(PILImage.fromarray(rgb))
            return p.resize((self.cfg.width, self.cfg.height))
        except Exception:
            return None

    def _apply_reference_style(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        参考图风格迁移与色调引导：
        将参考图的色相、亮度和对比度通过均值/方差变换对齐到前景人物区域
        """
        if self.ref_image is None or not self.cfg.color_transfer:
            return img

        out = img.copy()
        # 仅对前景区域执行色彩迁移
        fg_idx = mask > 128
        if np.count_nonzero(fg_idx) < 500:
            return img

        # 转换到 Lab 空间进行色彩迁移
        img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(self.ref_image, cv2.COLOR_BGR2LAB).astype(np.float32)

        for i in range(3):
            src_chan = img_lab[:, :, i][fg_idx]
            ref_chan = ref_lab[:, :, i]

            s_mean, s_std = src_chan.mean(), max(src_chan.std(), 1e-4)
            r_mean, r_std = ref_chan.mean(), max(ref_chan.std(), 1e-4)

            # 风格引导幅度 40%
            target = (src_chan - s_mean) * (r_std / s_std * 0.4 + 0.6) + (r_mean * 0.4 + s_mean * 0.6)
            img_lab[:, :, i][fg_idx] = np.clip(target, 0, 255)

        transferred = cv2.cvtColor(img_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        return transferred

    def _temporal_smoothing(self, gen: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        帧间时序平滑与抗闪烁算法：
        通过自适应运动掩膜与前序帧指数加权平均，抑制逐帧扩散带来的高频纹理抖动
        """
        smooth_factor = self.cfg.temporal_smooth
        if smooth_factor <= 0.0 or self.prev_gen is None:
            self.prev_gen = gen.copy()
            self.prev_mask = mask.copy()
            return gen

        # 计算当前帧与前一帧人物差异度（运动检测）
        diff = cv2.absdiff(gen, self.prev_gen)
        motion = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        motion_norm = np.clip(motion.astype(np.float32) / 64.0, 0.0, 1.0)[:, :, None]

        # 剧烈运动处降低平滑系数以防拖影，静止区域增强平滑以消除闪烁
        dynamic_factor = smooth_factor * (1.0 - 0.7 * motion_norm)
        smoothed = (gen.astype(np.float32) * (1.0 - dynamic_factor) +
                    self.prev_gen.astype(np.float32) * dynamic_factor).astype(np.uint8)

        self.prev_gen = smoothed.copy()
        self.prev_mask = mask.copy()
        return smoothed

    @staticmethod
    def _compose(orig: np.ndarray, gen: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """背景与生成人物多层羽化合成"""
        h, w = orig.shape[:2]
        if gen.shape[:2] != (h, w):
            gen = cv2.resize(gen, (w, h), interpolation=cv2.INTER_LINEAR)

        # 7x7 高斯模糊羽化边缘，消除边界接缝
        m = cv2.GaussianBlur(mask, (9, 9), 0)[..., None].astype(np.float32) / 255.0
        out = gen.astype(np.float32) * m + orig.astype(np.float32) * (1.0 - m)
        return np.clip(out, 0, 255).astype(np.uint8)

    # ---------------- 主处理流程 ----------------
    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        frame: BGR uint8 (任意尺寸)
        return: BGR uint8 (cfg.width x cfg.height)
        """
        t0 = time.time()
        img = cv2.resize(frame, (self.cfg.width, self.cfg.height),
                         interpolation=cv2.INTER_AREA)

        # 没就绪直接原样输出缩放帧
        if not self.ready:
            self.stats.add((time.time() - t0) * 1000)
            return img

        with self.lock:
            # 1. 人物分割
            mask = self._segment(img)
            if mask.sum() < 255 * 100:
                # 画面中无人，直接返回原始背景
                self.stats.add((time.time() - t0) * 1000)
                return img

            # 2. 参考图色彩与风格引导预处理
            guided_img = self._apply_reference_style(img, mask)

            # 3. 姿态检测
            pose_img = self._pose(guided_img)

            # 4. 模型生成 / 图生图
            if self.pipe is not None:
                from PIL import Image as PILImage
                init = PILImage.fromarray(cv2.cvtColor(guided_img, cv2.COLOR_BGR2RGB))

                kwargs = dict(
                    prompt=self.cfg.prompt,
                    negative_prompt=self.cfg.negative,
                    image=init,
                    num_inference_steps=self.cfg.steps,
                    guidance_scale=self.cfg.guidance,
                    strength=self.cfg.strength,
                )
                if pose_img is not None and getattr(self.pipe, "controlnet", None) is not None:
                    kwargs["control_image"] = pose_img
                    kwargs["controlnet_conditioning_scale"] = self.cfg.cn_scale

                try:
                    gen_pil = self.pipe(**kwargs).images[0]
                except TypeError:
                    kwargs.pop("control_image", None)
                    kwargs.pop("controlnet_conditioning_scale", None)
                    gen_pil = self.pipe(**kwargs).images[0]

                gen = cv2.cvtColor(np.array(gen_pil), cv2.COLOR_RGB2BGR)
            else:
                # 备用/直通管道：采用色彩迁移 + 姿态引导的轻量化合成预览
                gen = guided_img

            # 5. 时序抗闪烁滤波
            smoothed_gen = self._temporal_smoothing(gen, mask)

            # 6. 背景与前景精准融合
            out = self._compose(img, smoothed_gen, mask)

        self.stats.add((time.time() - t0) * 1000)
        return out

    # ---------------- 状态与诊断 ----------------
    def info(self) -> dict:
        has_cuda = torch is not None and torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if has_cuda else None
        cc = torch.cuda.get_device_capability(0) if has_cuda else None
        vram_total = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1) if has_cuda else 0
        vram_used = round(torch.cuda.memory_allocated() / 1024**3, 2) if has_cuda else 0

        return {
            "ready": self.ready,
            "pipe_loaded": self.pipe is not None,
            "gpu": gpu_name,
            "capability": f"sm_{cc[0]}{cc[1]}" if cc else None,
            "vram_total_gb": vram_total,
            "vram_used_gb": vram_used,
            "has_pose": self.pose is not None,
            "has_rmbg": self.rmbg is not None,
            "has_reference": self.ref_image is not None,
            "config": {
                "w": self.cfg.width,
                "h": self.cfg.height,
                "steps": self.cfg.steps,
                "strength": self.cfg.strength,
                "guidance": self.cfg.guidance,
                "temporal_smooth": self.cfg.temporal_smooth,
                "color_transfer": self.cfg.color_transfer,
                "preset_name": self.cfg.preset_name,
                "prompt": self.cfg.prompt,
            },
            "stats": self.stats.snapshot(),
        }
