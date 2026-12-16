"""Dedicated Colab session and single-worker queue for Real-ESRGAN."""
import asyncio
import base64
import json
import logging
import tempfile
import time
import uuid
from pathlib import Path

from .runtime import Runtime, AdapterError, ROOT, GPU_VRAM_GB, private_json

MODELS = ("realesr-animevideov3", "realesrgan-x4plus", "realesrgan-x4plus-anime")
DEFAULT_CONFIG = {
    "account_id": "",
    "gpu": "T4",
    "mode": "temporary",
    "idle_minutes": 30,
    "gpu_strategy": "single",
    "fallback_gpus": ["L4", "V100", "T4"],
    "auto_retry": False,
    "high_ram": False,
    "model": MODELS[0],
    "scale": 2,
    "tile": 128,
    "target_short": 0,
    "fit_target": True,
    "backend": "vulkan",
}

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
        self.config_path = Path(data_dir) / "upscale_config.json"
        self.config = self._load_config()
        self.worker = None
        self.current = None
        self.closing = False
        self.events_path = Path(data_dir) / "upscale_events.json"
        self.events = self._load_events()
        for job in db.list("upscale_jobs"):
            if job["status"] in ("queued", "running"):
                self.update(job["id"], status="failed", error="服务重启，请重新提交")
        if self.handle.get("state") in ("allocating", "bootstrapping", "stopping"):
            self._save(state="error" if self.handle.get("endpoint") else "allocation_unknown",
                       error="服务重启，请核对超分机器并关闭后再试")
            self._record({"time": time.time(), "state": self.handle.get("state"),
                          "message": "服务重启时关闭尚未确认，请核对超分机器"})

    def _load_events(self):
        if self.events_path.is_file():
            try:
                saved = json.loads(self.events_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                saved = []
            if isinstance(saved, list):
                return [item for item in saved if isinstance(item, dict) and item.get("message")][-400:]
        return [item for item in (self.handle.get("logs") or []) if isinstance(item, dict) and item.get("message")][-400:]

    def _record(self, entry):
        if not isinstance(entry, dict) or not entry.get("message"):
            return
        last = self.events[-1] if self.events else None
        if last and last.get("time") == entry.get("time") and last.get("message") == entry.get("message"):
            return
        self.events = (self.events + [entry])[-400:]
        private_json(self.events_path, self.events)

    async def _event(self, state=None, message=None):
        await super()._event(state, message)
        if message:
            logs = self.handle.get("logs") or []
            if logs:
                self._record(logs[-1])

    def _public(self):
        state = super()._public()
        state["logs"] = list(self.events)
        state["upscale_backend"] = self.handle.get("upscale_backend")
        state["upscale_backends"] = self.handle.get("upscale_backends") or []
        state["gpu_util"] = self.handle.get("gpu_util")
        return state

    def reserve_start(self, *args, **kwargs):
        super().reserve_start(*args, **kwargs)
        logs = self.handle.get("logs") or []
        if logs:
            self._record(logs[-1])
        return self._public()

    async def start(self, *args, **kwargs):
        try:
            return await super().start(*args, **kwargs)
        except Exception:
            # Release a newly allocated GPU when both Vulkan and CUDA checks fail.
            if self.handle.get("state") == "error" and self.handle.get("endpoint") and not self.closing:
                error = self.handle.get("error")
                await self.stop(reason="超分初始化失败")
                self._save(error=error)
            raise

    async def _prepare_service(self, target_gpu):
        await self._event("bootstrapping", "安装 Real-ESRGAN，同时检查 Vulkan 和 CUDA")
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
        result = await self.run_cell(code, timeout=900)
        if isinstance(result, str):
            gpu, backend, backends = result, None, []
        elif isinstance(result, dict) and result.get("gpu") and result.get("backend") in ("vulkan", "cuda"):
            gpu, backend = result["gpu"], result["backend"]
            raw = result.get("backends") if isinstance(result.get("backends"), list) else [backend]
            backends = [item for item in raw if item in ("vulkan", "cuda")]
            if backend not in backends:
                backends = [backend, *backends]
        else:
            raise AdapterError("超分运行时没有返回可用的计算方式")
        self._save(actual_gpu=gpu, upscale_backend=backend, upscale_backends=backends,
                   error=None, disconnected_at=None)
        if backends == ["vulkan", "cuda"]:
            await self._event(message="Vulkan 和 CUDA 都可用，可以在页面上选择")
        elif backends == ["vulkan"]:
            await self._event(message="仅 Vulkan 可用，视频超分使用 Vulkan")
        elif backends == ["cuda"]:
            await self._event(message="仅 CUDA 可用，视频超分使用 CUDA")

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

    def preview_path(self, ident):
        if not ident or Path(ident).name != ident:
            return None
        path = self.data_dir / "upscale_previews" / f"{ident}.jpg"
        return path if path.is_file() else None

    def clear_preview(self, ident):
        path = self.data_dir / "upscale_previews" / f"{ident}.jpg"
        path.unlink(missing_ok=True)
        job = self.db.get("upscale_jobs", ident)
        if job and job.get("preview"):
            self.update(ident, preview=False)

    async def refresh_preview(self, ident):
        try:
            payload = await self.control(ident, "preview")
            if not payload:
                return
            raw = base64.b64decode(payload, validate=True)
        except Exception:
            return
        folder = self.data_dir / "upscale_previews"
        folder.mkdir(exist_ok=True)
        path = folder / f"{ident}.jpg"
        temporary = folder / f"{ident}.tmp"
        temporary.write_bytes(raw)
        temporary.replace(path)
        self.update(ident, preview=True, preview_at=time.time())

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
        fit = body.get("fit_target", True)
        if type(fit) is not bool:
            raise ValueError("输出尺寸选项无效")
        if type(tile) is not int or tile not in (64, 128, 256, 512):
            raise ValueError("分块大小无效")
        available = self.handle.get("upscale_backends") or [self.handle.get("upscale_backend")]
        backend = body.get("backend") or self.handle.get("upscale_backend") or self.config.get("backend")
        if backend not in available:
            raise ValueError("所选超分方式当前不可用")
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
                          options={"scale": scale, "tile": tile, "model": model, "target_short": target,
                                   "fit_target": fit, "backend": backend}, progress=0)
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
                    if info.get("memory_total"):
                        self._save(memory_used=info.get("memory_used"), memory_total=info["memory_total"],
                                   gpu_util=info.get("gpu_util"))
                    await self.refresh_preview(ident)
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
                self.clear_preview(ident)
            return await self.gallery.archive(ident, bytes(content), "upscale.mp4",
                {"mode": "video_" + job["options"].get("backend", "cuda"), **job["options"]}, parent_id=job["parent"],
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
        except Exception as exc:
            await self._event(message=f"关闭未成功，超分机器可能仍在运行：{exc}")
            raise
        finally:
            self.closing = False

    async def reset(self):
        try:
            await self.shutdown_jobs()
            return await super().reset()
        finally:
            self.closing = False

    async def idle_tick(self):
        if self.handle.get("mode") == "persistent":
            return
        if self.handle.get("state") == "ready" and not self.closing and (not self.worker or self.worker.done()):
            if time.time() - self.last_activity >= 60 * self.handle.get("idle_minutes", 30):
                await self.stop(trigger="idle_watchdog", require_ready=True)

    async def status(self):
        state = await super().status()
        if (self.handle.get("endpoint") and self.handle.get("state") == "ready"
                and not self.kernel_lock.locked() and not self.closing
                and time.monotonic() - getattr(self, "_gpu_checked", 0) > 5):
            self._gpu_checked = time.monotonic()
            try:
                stats = await self.run_cell(
                    "print('UPSCALE_RESULT:' + json.dumps(ds_upscale.gpu_stats()))", timeout=20)
                if isinstance(stats, dict) and stats.get("memory_total"):
                    self._save(memory_used=stats.get("memory_used"), memory_total=stats["memory_total"],
                               gpu_util=stats.get("gpu_util"))
                    state.update(memory_used=stats.get("memory_used"), memory_total=stats["memory_total"],
                                 gpu_util=stats.get("gpu_util"))
            except Exception:
                pass
        state["gpu_util"] = self.handle.get("gpu_util")
        return state

    def _load_config(self):
        config = dict(DEFAULT_CONFIG)
        if self.config_path.is_file():
            try:
                saved = json.loads(self.config_path.read_text())
            except (OSError, json.JSONDecodeError):
                saved = {}
            if isinstance(saved, dict):
                config.update({key: saved[key] for key in DEFAULT_CONFIG if key in saved})
        return config

    def update_config(self, body):
        if not isinstance(body, dict):
            raise ValueError("配置格式无效")
        config = dict(self.config)
        config.update({key: body[key] for key in DEFAULT_CONFIG if key in body})
        gpu = str(config.get("gpu") or "").upper()
        if gpu not in GPU_VRAM_GB:
            raise ValueError("超分需要 GPU，优先使用 Vulkan，不可用时使用 CUDA")
        if config.get("mode") not in ("temporary", "persistent"):
            raise ValueError("运行模式无效")
        idle = config.get("idle_minutes")
        if type(idle) is not int or not 1 <= idle <= 1440:
            raise ValueError("空闲关机时间须为 1 到 1440 分钟")
        if config.get("gpu_strategy") not in ("single", "fallback"):
            raise ValueError("抢卡策略无效")
        fallback = config.get("fallback_gpus")
        if not isinstance(fallback, list) or any(str(item).upper() not in GPU_VRAM_GB for item in fallback):
            raise ValueError("候选 GPU 无效")
        if config.get("model") not in MODELS:
            raise ValueError("超分模型无效")
        scale = config.get("scale")
        if type(scale) is not int or scale not in (2, 3, 4) or (config["model"] != MODELS[0] and scale != 4):
            raise ValueError("放大倍率无效")
        if config.get("tile") not in (64, 128, 256, 512):
            raise ValueError("分块大小无效")
        if config.get("target_short") not in (0, 1080, 1440, 2160, 4320):
            raise ValueError("目标分辨率无效")
        if type(config.get("fit_target")) is not bool:
            raise ValueError("输出尺寸选项无效")
        if config.get("backend") not in ("vulkan", "cuda"):
            raise ValueError("超分方式无效")
        config.update(
            gpu=gpu,
            fallback_gpus=[str(item).upper() for item in fallback],
            auto_retry=bool(config.get("auto_retry")),
            high_ram=bool(config.get("high_ram")),
            account_id=str(config.get("account_id") or ""),
        )
        self.config = config
        self.config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
        return dict(config)
