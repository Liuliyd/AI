#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZapSwap 核心组件与管线自动化单元测试
"""
import os
import sys
import json
import unittest
import numpy as np

# 加入项目路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "server"))

from pipeline import BodySwapPipeline, Config, Stats
from rvc_pipeline import AudioRvcPipeline, AudioConfig, AudioStats


class TestAudioRvcPipeline(unittest.TestCase):
    def setUp(self):
        self.cfg = AudioConfig(sample_rate=24000, chunk_size=1024, pitch_shift=4.0)
        self.pipe = AudioRvcPipeline(self.cfg)

    def test_audio_chunk_processing(self):
        # 创建 1024 个采样点的正弦波模拟人声
        t = np.linspace(0, 1024 / 24000, 1024, endpoint=False)
        sine_wave = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

        out = self.pipe.process_chunk(sine_wave)
        self.assertEqual(len(out), len(sine_wave))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertTrue(np.max(np.abs(out)) <= 1.0)

    def test_audio_pitch_shift(self):
        self.pipe.set_pitch(-3.0)
        self.assertEqual(self.pipe.cfg.pitch_shift, -3.0)

    def test_noise_gate(self):
        # 微弱底噪
        noise = (0.0001 * np.random.randn(1024)).astype(np.float32)
        out = self.pipe._apply_noise_gate(noise)
        self.assertTrue(np.max(np.abs(out)) <= np.max(np.abs(noise)))

    def test_audio_info(self):
        info = self.pipe.info()
        self.assertTrue(info["ready"])
        self.assertEqual(info["sample_rate"], 24000)
        self.assertIn("stats", info)


class TestVideoPipeline(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(width=128, height=128, steps=1)
        self.pipe = BodySwapPipeline(self.cfg)

    def test_compose_blending(self):
        orig = np.full((128, 128, 3), 50, dtype=np.uint8)
        gen = np.full((128, 128, 3), 200, dtype=np.uint8)
        mask = np.full((128, 128), 255, dtype=np.uint8)

        composed = BodySwapPipeline._compose(orig, gen, mask)
        self.assertEqual(composed.shape, orig.shape)
        # 中心区域应接近生成图
        self.assertTrue(np.mean(composed[40:80, 40:80]) > 150)

    def test_temporal_smoothing(self):
        frame1 = np.full((128, 128, 3), 100, dtype=np.uint8)
        frame2 = np.full((128, 128, 3), 120, dtype=np.uint8)
        mask = np.full((128, 128), 255, dtype=np.uint8)

        self.pipe.cfg.temporal_smooth = 0.5
        smoothed1 = self.pipe._temporal_smoothing(frame1, mask)
        smoothed2 = self.pipe._temporal_smoothing(frame2, mask)
        self.assertEqual(smoothed2.shape, frame2.shape)
        # 平滑后中间值应介于两者之间
        self.assertTrue(np.all(smoothed2 >= 100))
        self.assertTrue(np.all(smoothed2 <= 120))

    def test_set_reference(self):
        ref = np.zeros((200, 200, 3), dtype=np.uint8)
        self.pipe.set_reference(ref)
        self.assertIsNotNone(self.pipe.ref_image)
        self.assertEqual(self.pipe.ref_image.shape, (128, 128, 3))


class TestPresetsConfig(unittest.TestCase):
    def test_presets_json_validity(self):
        preset_file = os.path.join(PROJECT_ROOT, "configs", "presets.json")
        self.assertTrue(os.path.exists(preset_file))
        with open(preset_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        presets = data.get("presets", {})
        self.assertIn("realistic", presets)
        self.assertIn("anime", presets)
        self.assertIn("cyberpunk", presets)
        self.assertIn("vtuber", presets)
        for name, p in presets.items():
            self.assertIn("width", p)
            self.assertIn("steps", p)
            self.assertIn("strength", p)
            self.assertIn("prompt", p)


if __name__ == "__main__":
    unittest.main()
