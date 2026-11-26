#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZapSwap 服务端 API 自动化测试
"""
import os
import sys
import unittest
try:
    from fastapi.testclient import TestClient
    HAS_TESTCLIENT = True
except Exception:
    HAS_TESTCLIENT = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "server"))

import app
from app import app as fastapi_app


class TestServerEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HAS_TESTCLIENT:
            raise unittest.SkipTest("fastapi.testclient or httpx is not available")
        # 初始化管线
        app.PIPELINE = app.BodySwapPipeline(app.Config())
        app.PIPELINE.ready = True
        app.AUDIO_PIPELINE = app.AudioRvcPipeline(app.AudioConfig())
        cls.client = TestClient(fastapi_app)

    def test_root_json(self):
        resp = self.client.get("/", headers={"accept": "application/json"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["service"], "zapswap")

    def test_status_endpoint(self):
        resp = self.client.get("/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertIn("config", data)
        self.assertIn("audio", data)

    def test_presets_list_and_apply(self):
        resp = self.client.get("/api/v1/presets")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("presets", data)

        # 应用预设
        resp2 = self.client.post("/api/v1/preset/anime")
        self.assertEqual(resp2.status_code, 200)
        res_data = resp2.json()
        self.assertTrue(res_data["ok"])
        self.assertEqual(app.PIPELINE.cfg.preset_name, "anime")

    def test_config_update(self):
        resp = self.client.post("/config", json={"strength": 0.62, "steps": 5})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(app.PIPELINE.cfg.strength, 0.62)
        self.assertEqual(app.PIPELINE.cfg.steps, 5)

    def test_audio_config_update(self):
        resp = self.client.post("/audio/config", json={"pitch_shift": 4.5, "dry_wet": 0.8})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(app.AUDIO_PIPELINE.cfg.pitch_shift, 4.5)
        self.assertEqual(app.AUDIO_PIPELINE.cfg.dry_wet, 0.8)


if __name__ == "__main__":
    unittest.main()
