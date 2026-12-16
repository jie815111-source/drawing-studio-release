import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from .cu_accounting import CuLedger
from .database import Database
from .runtime import AdapterError, Runtime
from .upscale_runtime import UpscaleRuntime


class UpscaleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        env = patch.dict(os.environ, {"DRAWING_DATA": str(root)})
        env.start()
        self.addCleanup(env.stop)
        self.db = Database(root / "db.sqlite3")
        self.rt = UpscaleRuntime(dict, self.db, AsyncMock(), None, root,
                                 cu_ledger=CuLedger(root / "ledger.json"),
                                 protected_endpoints=lambda: ["drawing", "llm"])
        self.rt.gpus = AsyncMock(return_value={"gpus": [{"id": "T4"}], "balance": 200})
        self.rt._list_assignments = AsyncMock(return_value=[])
        self.rt.quota = AsyncMock(return_value=None)
        self.rt.execute = AsyncMock(return_value={"stdout": 'UPSCALE_RESULT:{"gpu":"T4","backend":"vulkan","backends":["vulkan","cuda"]}'})
        self.rt._tun_call = AsyncMock(return_value={
            "endpoint": "upscale", "runtimeProxyInfo": {"url": "https://example.invalid", "token": "test"}
        })

    async def test_separate_machine_and_shutdown(self):
        drawing = Runtime(dict)
        drawing._save(state="ready", endpoint="drawing")
        await self.rt.start("T4")
        self.assertEqual(self.rt.handle["state"], "ready")
        self.assertEqual(self.rt.handle["upscale_backend"], "vulkan")
        self.assertEqual(self.rt.handle["upscale_backends"], ["vulkan", "cuda"])
        self.assertTrue(any("Vulkan 和 CUDA 都可用" in item["message"] for item in self.rt.events))
        self.assertNotIn("ComfyUI", self.rt.execute.call_args.args[0])
        self.assertTrue(self.rt.cu_ledger.summary()["scopes"]["upscale"]["active"])
        self.rt._assignments = AsyncMock(side_effect=[[{"endpoint": "upscale"}], []])
        self.rt._tun = AsyncMock(return_value={"token": "test"})
        await self.rt.stop()
        self.assertEqual(self.rt.handle["state"], "off")
        self.assertEqual(Runtime(dict).handle["endpoint"], "drawing")
        self.assertEqual(self.rt._tun.call_args.args[1], "/tun/m/unassign/upscale")

    async def test_start_and_stop_logs_survive_restart(self):
        await self.rt.start("T4")
        self.rt._assignments = AsyncMock(side_effect=[[{"endpoint": "upscale"}], []])
        self.rt._tun = AsyncMock(return_value={"token": "test"})
        await self.rt.stop(reason="手动关闭超分机器")
        messages = [item["message"] for item in self.rt.events]
        self.assertTrue(any("已就绪" in message for message in messages))
        self.assertTrue(any("已确认释放" in message for message in messages))
        await self.rt.start("T4")
        self.assertTrue(any("已确认释放" in item["message"] for item in self.rt.events))
        restored = UpscaleRuntime(dict, self.db, AsyncMock(), None, self.rt.data_dir,
                                  cu_ledger=self.rt.cu_ledger, protected_endpoints=lambda: ["drawing", "llm"])
        self.assertTrue(any("已确认释放" in item["message"] for item in restored._public()["logs"]))

    async def test_failed_stop_is_logged(self):
        await self.rt.start("T4")
        self.rt._assignments = AsyncMock(return_value=[{"endpoint": "upscale"}])
        self.rt._tun = AsyncMock(return_value={"token": "test"})
        with self.assertRaises(AdapterError):
            await self.rt.stop(reason="手动关闭超分机器")
        self.assertTrue(any("关闭未成功" in item["message"] for item in self.rt._public()["logs"]))
        self.assertEqual(self.rt.handle["state"], "stopping")

    async def test_reject_shared_endpoint(self):
        self.rt._tun_call.return_value["endpoint"] = "llm"
        with self.assertRaises(AdapterError):
            await self.rt.start("T4")
        self.rt.execute.assert_not_called()
        self.assertFalse(self.rt.handle.get("endpoint"))

    async def test_shutdown_cancels_queue(self):
        await self.rt.start("T4")

        async def wait(job):
            await asyncio.Event().wait()
        self.rt.run_job = wait
        folder = self.rt.data_dir / "uploads"
        folder.mkdir(exist_ok=True)
        (folder / "sample.mp4").touch()
        for _ in range(2):
            self.rt.submit(dict(source_video="sample.mp4", ncnn_model="realesr-animevideov3", scale=2, tile=128))
        await asyncio.sleep(0)
        await self.rt.shutdown_jobs()
        self.assertEqual([j["status"] for j in self.db.list("upscale_jobs")], ["cancelled", "cancelled"])

    async def test_target_resolution(self):
        from colab.video_upscale import output_plan, MODELS
        self.assertEqual(output_plan(720, 1280, MODELS[0], 2, 2160),
                         (3, "scale=2160:3840:flags=lanczos,setsar=1"))
        self.assertEqual(output_plan(854, 480, MODELS[1], 4, 1080),
                         (4, "scale=1922:1080:flags=lanczos,setsar=1"))
        self.assertEqual(output_plan(1280, 720, MODELS[1], 4, 2160, False),
                         (4, "pad=ceil(iw/2)*2:ceil(ih/2)*2"))
        await self.rt.start("T4")
        with self.assertRaisesRegex(ValueError, "目标分辨率"):
            self.rt.submit(dict(ncnn_model=MODELS[0], scale=2, tile=128, target_short=999))

    async def test_cuda_fallback_is_recorded(self):
        self.rt.execute = AsyncMock(return_value={
            "stdout": 'UPSCALE_RESULT:{"gpu":"T4","backend":"cuda","backends":["cuda"],"vulkan_error":"vkCreateInstance failed"}'
        })
        await self.rt.start("T4")
        self.assertEqual(self.rt.handle["upscale_backend"], "cuda")
        self.assertTrue(any("仅 CUDA 可用" in item["message"] for item in self.rt.events))
        with self.assertRaisesRegex(ValueError, "超分方式"):
            self.rt.submit(dict(ncnn_model="realesr-animevideov3", scale=2, tile=128, backend="vulkan"))

    async def test_choose_backend_when_both_available(self):
        await self.rt.start("T4")
        folder = self.rt.data_dir / "uploads"
        folder.mkdir(exist_ok=True)
        (folder / "sample.mp4").touch()
        job = self.rt.submit(dict(source_video="sample.mp4", ncnn_model="realesr-animevideov3",
                                  scale=2, tile=128, backend="cuda"))
        self.assertEqual(job["options"]["backend"], "cuda")
        await self.rt.shutdown_jobs()
