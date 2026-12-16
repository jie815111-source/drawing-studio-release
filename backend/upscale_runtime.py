"""Dedicated Colab session and single-worker queue for Real-ESRGAN."""
import asyncio
import base64
import json
import logging
import tempfile
import time
import uuid
from pathlib import Path

from .runtime import Runtime, AdapterError, ROOT

log = logging.getLogger(__name__)


class UpscaleRuntime(Runtime):
    state_filename = "upscale_runtime.json"
    service_name = "视频超分"
    health_code = """
import json, subprocess
print('DRAWING_HEALTH:'+json.dumps({
    'ok': 'ds_upscale' in globals(),
    'memory': subprocess.getoutput('nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits')
}))
"""

    def __init__(self, settings, db, gallery, drive, data_dir, **kwargs):
        super().__init__(settings, scope="upscale", **kwargs)
        self.db, self.gallery, self.drive, self.data_dir = db, gallery, drive, data_dir
        self.worker = None
        self.current = None
        self.closing = False
        for job in db.list("upscale_jobs"):
            if job["status"] in ("queued", "running"):
                self.update(job["id"], status="failed", error="服务重启，请重新提交")
        if self.handle.get("state") in ("allocating", "bootstrapping", "stopping"):
            self._save(state="error" if self.handle.get("endpoint") else "allocation_unknown",
                       error="服务重启，请核对超分机器并关闭后再试")

    async def start(self, *args, **kwargs):
        try:
            return await super().start(*args, **kwargs)
        except Exception:
            # Release a newly allocated GPU when the Vulkan test or installation fails.
            if self.handle.get("state") == "error" and self.handle.get("endpoint") and not self.closing:
                error = self.handle.get("error")
                await self.stop(reason="超分初始化失败")
                self._save(error=error)
            raise

    async def _prepare_service(self, target_gpu):
        await self._event("bootstrapping", "安装 Real-ESRGAN，检查 FFmpeg 和 Vulkan")
        source = (ROOT / "colab" / "video_upscale.py").read_text()
        code = f"""
import importlib.util, json, pathlib
ds_path = pathlib.Path('/content/drawing_upscale.py')
ds_path.write_text({source!r})
ds_spec = importlib.util.spec_from_file_location('drawing_upscale', ds_path)
ds_upscale = importlib.util.module_from_spec(ds_spec)
ds_spec.loader.exec_module(ds_upscale)
ds_gpu = ds_upscale.prepare()
print('UPSCALE_RESULT:' + json.dumps(ds_gpu))
"""
        gpu = await self.run_cell(code, timeout=900)
        self._save(actual_gpu=gpu, error=None, disconnected_at=None)

    async def run_cell(self, code, timeout=120):
        response = await self.execute(code, timeout=timeout)
        if response.get("executionError"):
            raise AdapterError(str(response["executionError"].get("value", "超分执行失败"))[-800:])
        for line in reversed(response["stdout"].splitlines()):
            if line.startswith("UPSCALE_RESULT:"):
                return json.loads(line.split(":", 1)[1])
        raise AdapterError("超分运行时未返回完整结果")

    async def control(self, ident, action, value=None):
        return await self.run_cell(
            f"print('UPSCALE_RESULT:' + json.dumps(ds_upscale.control({ident!r}, {action!r}, {value!r})))"
        )

    def update(self, ident, **values):
        return self.db.save("upscale_jobs", {"id": ident, **values})

    def submit(self, body):
        if self.closing or self.handle.get("state") != "ready":
            raise AdapterError("请先启动视频超分机器")
        model = body.get("ncnn_model")
        scale, tile = body.get("scale"), body.get("tile")
        if model not in ("realesr-animevideov3", "realesrgan-x4plus", "realesrgan-x4plus-anime"):
            raise ValueError("超分模型无效")
        if type(scale) is not int or scale not in (2, 3, 4) or (model != "realesr-animevideov3" and scale != 4):
            raise ValueError("放大倍率无效")
        target = body.get("target_short", 0)
        if type(target) is not int or target not in (0, 1080, 1440, 2160, 4320):
            raise ValueError("目标分辨率无效")
        if type(tile) is not int or tile not in (64, 128, 256, 512):
            raise ValueError("分块大小无效")
        parent = body.get("source_video_id")
        name = body.get("source_video")
        if parent:
            record = self.db.get("gallery", parent)
            if not record or record.get("media_type") != "video":
                raise ValueError("图库视频不存在")
            name = record["filename"]
        elif not isinstance(name, str) or Path(name).name != name or not (self.data_dir / "uploads" / name).is_file():
            raise ValueError("请重新上传视频")
        job = self.update(uuid.uuid4().hex, status="queued", filename=name, parent=parent,
                          options={"scale": scale, "tile": tile, "model": model, "target_short": target}, progress=0)
        self.touch_activity()
        if not self.worker or self.worker.done():
            self.worker = asyncio.create_task(self.consume())
        return job

    async def consume(self):
        while not self.closing:
            pending = [j for j in self.db.list("upscale_jobs") if j["status"] == "queued"]
            if not pending:
                return
            job = pending[-1]
            ident = job["id"]
            self.update(ident, status="running", stage="传输视频")
            self.current = asyncio.create_task(self.run_job(job))
            try:
                result = await self.current
                self.update(ident, status="completed", progress=100, result=result["url"])
            except asyncio.CancelledError:
                self.update(ident, status="cancelled")
            except Exception as exc:
                self.update(ident, status="failed", error=str(exc)[:800])
            finally:
                self.current = None
                self.touch_activity(persist=True)

    async def run_job(self, job):
        ident = job["id"]
        source = self.data_dir / "uploads" / job["filename"]
        parent = self.db.get("gallery", job["parent"]) if job["parent"] else None
        with tempfile.TemporaryDirectory() as temp:
            if job["parent"]:
                if not parent:
                    raise ValueError("原视频已从图库移除")
                source = Path(parent.get("local_path") or "")
                if not source.is_file():
                    source = Path(temp) / "source.mp4"
                    await self.drive.download(parent["drive_file_id"], source)
            try:
                size = source.stat().st_size
                with source.open("rb") as file:
                    while chunk := file.read(512 * 1024):
                        offset = await self.control(ident, "write", base64.b64encode(chunk).decode())
                        if offset != file.tell():
                            raise AdapterError("视频上传长度不符")
                        self.update(ident, progress=int(10 * offset / size))
                await self.control(ident, "start", job["options"])
                while True:
                    info = await self.control(ident, "status")
                    if "size" in info:
                        break
                    count, total = info["frames"]
                    self.update(ident, stage=f"超分中 · {count} 帧",
                                progress=10 + min(79, int(80 * count / total)) if total else 10)
                    await asyncio.sleep(2)
                content = bytearray()
                while len(content) < info["size"]:
                    chunk = base64.b64decode(await self.control(ident, "read", len(content)), validate=True)
                    if not chunk:
                        raise AdapterError("视频回传不完整")
                    content.extend(chunk)
                    self.update(ident, stage="回传视频", progress=90 + int(9 * len(content) / info["size"]))
            finally:
                try:
                    await self.control(ident, "clean")
                except Exception:
                    log.warning("超分临时文件清理失败 %s", ident)
            return await self.gallery.archive(ident, bytes(content), "upscale.mp4",
                {"mode": "video_ncnn", **job["options"]}, parent_id=job["parent"],
                project=(parent or {}).get("project"))

    async def shutdown_jobs(self):
        self.closing = True
        for job in self.db.list("upscale_jobs"):
            if job["status"] == "queued":
                self.update(job["id"], status="cancelled")
        if self.current:
            self.current.cancel()
        if self.worker:
            await asyncio.gather(self.worker, return_exceptions=True)

    async def stop(self, **kwargs):
        if self.closing:
            raise AdapterError("正在关闭超分机器")
        try:
            await self.shutdown_jobs()
            return await super().stop(**kwargs)
        finally:
            self.closing = False

    async def idle_tick(self):
        if self.handle.get("state") == "ready" and not self.closing and (not self.worker or self.worker.done()):
            if time.time() - self.last_activity >= 60 * self.handle.get("idle_minutes", 30):
                await self.stop(trigger="idle_watchdog", require_ready=True)
