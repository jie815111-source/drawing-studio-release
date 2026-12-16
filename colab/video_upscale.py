"""Real-ESRGAN worker for the dedicated Colab session. Vulkan first, then CUDA."""
import hashlib
from itertools import chain
from queue import Empty, Full, Queue
import shutil
import subprocess
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path

import base64
import json
import os
import sys
import signal

ROOT = Path("/content/DrawingUpscale")

URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip"
SHA256 = "e5aa6eb131234b87c0c51f82b89390f5e3e642b7b70f2b9bbe95b6a285a40c96"
MODELS = ["realesr-animevideov3", "realesrgan-x4plus", "realesrgan-x4plus-anime"]
BATCH = 32
WEIGHTS = {
    "realesr-animevideov3": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        2504012,
    ),
    "realesrgan-x4plus": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        67040989,
    ),
    "realesrgan-x4plus-anime": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        17938799,
    ),
}


def install():
    root = ROOT / "drawing-ncnn-20220424"
    if not root.exists():
        with tempfile.TemporaryDirectory(dir=root.parent) as temp:
            archive = Path(temp) / "release.zip"
            with urllib.request.urlopen(URL, timeout=90) as response, archive.open("wb") as file:
                shutil.copyfileobj(response, file)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
                raise RuntimeError("Real-ESRGAN 安装包校验失败，请重新提交")
            staging = Path(temp) / "ncnn"
            with zipfile.ZipFile(archive) as package:
                package.extractall(staging)
            (staging / "realesrgan-ncnn-vulkan").chmod(0o755)
            staging.rename(root)
    return root / "realesrgan-ncnn-vulkan"


def output_plan(width, height, model, scale, target, fit=True):
    if target and model == MODELS[0]:
        short = min(width, height)
        scale = next((n for n in (2, 3, 4) if n * short >= target), 4)
    if not target or not fit:
        return scale, "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    short = min(width, height)
    def edge(n):
        return max(2, (n * target + short) // (2 * short) * 2)
    return scale, f"scale={edge(width)}:{edge(height)}:flags=lanczos,setsar=1"


def save_preview(image_path, folder):
    from PIL import Image
    preview = folder / "preview.jpg"
    temporary = folder / "preview.tmp"
    with Image.open(image_path) as image:
        frame = image.convert("RGB")
        frame.thumbnail((1280, 1280))
        frame.save(temporary, "JPEG", quality=80)
    temporary.replace(preview)


def gpu_stats():
    text = subprocess.getoutput(
        "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits"
    )
    used, total, util = [part.strip() for part in text.splitlines()[0].split(",")]
    return {
        "memory_used": int(float(used) * 1024 ** 2),
        "memory_total": int(float(total) * 1024 ** 2),
        "gpu_util": int(float(util)),
    }


def weight_path(model):
    url, size = WEIGHTS[model]
    folder = ROOT / "weights"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(url).name
    if not path.is_file() or path.stat().st_size != size:
        temporary = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=180) as response, temporary.open("wb") as file:
            shutil.copyfileobj(response, file)
        if temporary.stat().st_size != size:
            temporary.unlink(missing_ok=True)
            raise RuntimeError("Real-ESRGAN 权重下载不完整，请重新启动超分机器")
        temporary.replace(path)
    return path


def build_model(model):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ResidualDenseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(64, 32, 3, 1, 1)
            self.conv2 = nn.Conv2d(96, 32, 3, 1, 1)
            self.conv3 = nn.Conv2d(128, 32, 3, 1, 1)
            self.conv4 = nn.Conv2d(160, 32, 3, 1, 1)
            self.conv5 = nn.Conv2d(192, 64, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self):
            super().__init__()
            self.rdb1 = ResidualDenseBlock()
            self.rdb2 = ResidualDenseBlock()
            self.rdb3 = ResidualDenseBlock()

        def forward(self, x):
            out = self.rdb1(x)
            out = self.rdb2(out)
            out = self.rdb3(out)
            return out * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self, blocks):
            super().__init__()
            self.conv_first = nn.Conv2d(3, 64, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB() for _ in range(blocks)])
            self.conv_body = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            feat = self.conv_first(x)
            feat = feat + self.conv_body(self.body(feat))
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    class CompactNet(nn.Module):
        def __init__(self):
            super().__init__()
            body = [nn.Conv2d(3, 64, 3, 1, 1), nn.PReLU(64)]
            for _ in range(16):
                body.extend((nn.Conv2d(64, 64, 3, 1, 1), nn.PReLU(64)))
            body.append(nn.Conv2d(64, 48, 3, 1, 1))
            self.body = nn.ModuleList(body)
            self.upsampler = nn.PixelShuffle(4)

        def forward(self, x):
            out = x
            for layer in self.body:
                out = layer(out)
            return self.upsampler(out) + F.interpolate(x, scale_factor=4, mode="nearest")

    network = CompactNet() if model == MODELS[0] else RRDBNet(6 if model == MODELS[2] else 23)
    checkpoint = torch.load(weight_path(model), map_location="cpu", weights_only=True)
    state = checkpoint.get("params_ema") or checkpoint.get("params") or checkpoint
    network.load_state_dict(state, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network.eval().to(device)
    if device.type == "cuda":
        network.half()
    return network, device


def enhance(network, device, image, scale, tile):
    import numpy as np
    import torch
    from PIL import Image

    rgb = image.convert("RGB")
    tensor = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).unsqueeze(0).float().div(255)
    tensor = tensor.to(device)
    if next(network.parameters()).dtype == torch.float16:
        tensor = tensor.half()
    _, _, height, width = tensor.shape
    output = tensor.new_zeros((1, 3, height * 4, width * 4))
    tile = max(16, int(tile))
    pad = 10
    with torch.inference_mode():
        for top in range(0, height, tile):
            for left in range(0, width, tile):
                bottom, right = min(top + tile, height), min(left + tile, width)
                top_pad, left_pad = max(top - pad, 0), max(left - pad, 0)
                bottom_pad, right_pad = min(bottom + pad, height), min(right + pad, width)
                piece = network(tensor[:, :, top_pad:bottom_pad, left_pad:right_pad])
                output[:, :, top * 4:bottom * 4, left * 4:right * 4] = piece[
                    :, :, (top - top_pad) * 4:(bottom - top_pad) * 4, (left - left_pad) * 4:(right - left_pad) * 4
                ]
    frame = output.squeeze(0).float().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
    result = Image.fromarray(frame, "RGB")
    if scale != 4:
        result = result.resize((width * scale, height * scale), Image.Resampling.LANCZOS)
    return result


def process(frames, source, output, fps, network, device, model, scale, tile, temp, progress, target=0, fit=True):
    first = next(frames, None)
    if first is None:
        raise ValueError("视频没有可解码的画面")
    rotation = getattr(first, "rotation", 0) % 360
    width, height = first.width, first.height
    if rotation in (90, 270):
        width, height = height, width
    scale, filters = output_plan(width, height, model, scale, target, fit)
    filters = {90: "transpose=cclock,", 180: "hflip,vflip,", 270: "transpose=clock,"}.get(rotation, "") + filters
    frames = chain([first], frames)
    command = ["ffmpeg", "-v", "error", "-f", "image2pipe", "-framerate", str(fps),
               "-vcodec", "png", "-i", "pipe:0", "-i", str(source), "-map", "0:v:0",
               "-map", "1:a:0?", "-vf", filters, "-c:v", "libx264",
               "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(output)]
    with (temp / "ffmpeg.log").open("w+") as log:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        decoded, upscaled = Queue(maxsize=2), Queue(maxsize=2)
        errors = []
        stop = threading.Event()

        def put(queue, item):
            while not stop.is_set():
                try:
                    queue.put(item, timeout=0.2)
                    return True
                except Full:
                    pass
            return False

        def take(queue):
            while not stop.is_set():
                try:
                    return queue.get(timeout=0.2)
                except Empty:
                    pass
            return None

        def fail(exc):
            errors.append(exc)
            stop.set()

        def decode():
            try:
                index = 0
                batch = []
                folder = None
                for frame in frames:
                    if folder is None:
                        folder = temp / f"in-{index}"
                        folder.mkdir()
                    name = f"{len(batch):04d}.png"
                    frame.to_image().save(folder / name)
                    batch.append(name)
                    if len(batch) == BATCH:
                        if not put(decoded, (folder, batch)):
                            return
                        index += 1
                        batch, folder = [], None
                if batch:
                    if not put(decoded, (folder, batch)):
                        return
                put(decoded, None)
            except Exception as exc:
                fail(exc)

        def upscale():
            try:
                while True:
                    item = take(decoded)
                    if item is None:
                        put(upscaled, None)
                        return
                    folder, names = item
                    results = temp / folder.name.replace("in-", "out-", 1)
                    results.mkdir()
                    from PIL import Image
                    try:
                        for name in names:
                            with Image.open(folder / name) as image:
                                enhance(network, device, image, scale, tile).save(results / name)
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower():
                            raise RuntimeError("显存不足，请把分块调小后重试") from exc
                        raise RuntimeError(f"CUDA 超分失败：{exc}") from exc
                    if not all((results / name).is_file() for name in names):
                        raise RuntimeError("CUDA 超分没有写出完整画面")
                    shutil.rmtree(folder, ignore_errors=True)
                    if not put(upscaled, (results, names)):
                        return
            except Exception as exc:
                fail(exc)

        try:
            workers = [threading.Thread(target=decode), threading.Thread(target=upscale)]
            for worker in workers:
                worker.start()
            count = 0
            while True:
                item = take(upscaled)
                if item is None:
                    break
                results, names = item
                for name in names:
                    with (results / name).open("rb") as image:
                        shutil.copyfileobj(image, encoder.stdin)
                    count += 1
                    progress(count)
                    try:
                        save_preview(results / name, temp)
                    except Exception:
                        pass
                shutil.rmtree(results, ignore_errors=True)
            for worker in workers:
                worker.join()
            if errors:
                raise errors[0]
            if not count:
                raise RuntimeError("超分没有产出画面")
            encoder.stdin.close()
            if encoder.wait(timeout=300) or not count:
                raise BrokenPipeError
        except BrokenPipeError as exc:
            log.seek(0)
            raise RuntimeError("视频编码失败：" + log.read()[-600:]) from exc
        finally:
            stop.set()
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
            if not encoder.stdin.closed:
                encoder.stdin.close()


def prepare():
    ROOT.mkdir(exist_ok=True)
    if not shutil.which("ffmpeg"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "ffmpeg"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "av", "Pillow"], check=True)
    vulkan_ok, vulkan_detail = vulkan_probe()
    cuda_ok, cuda_detail = cuda_probe()
    backends = [name for name, ok in (("vulkan", vulkan_ok), ("cuda", cuda_ok)) if ok]
    if not backends:
        raise RuntimeError("Vulkan 和 CUDA 都不可用。" + vulkan_detail + " " + cuda_detail)
    backend = backends[0]
    (ROOT / "backend").write_text(backend)
    (ROOT / "backends").write_text(json.dumps(backends))
    result = {"gpu": gpu_name(), "backend": backend, "backends": backends}
    if not vulkan_ok:
        result["vulkan_error"] = vulkan_detail[-240:]
    if not cuda_ok:
        result["cuda_error"] = cuda_detail[-240:]
    return result


def gpu_name():
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    except Exception:
        return ""


def vulkan_probe():
    try:
        binary = install()
    except Exception as exc:
        return False, str(exc)[-200:]
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        src, dest = Path(tmp) / "test.png", Path(tmp) / "out.png"
        Image.new("RGB", (64, 64)).save(src)
        try:
            probe = subprocess.run(
                [str(binary), "-i", str(src), "-o", str(dest), "-n", MODELS[0],
                 "-s", "2", "-t", "64", "-g", "0"],
                cwd=binary.parent, capture_output=True, timeout=90)
        except Exception as exc:
            return False, str(exc)[-200:]
        if probe.returncode or not dest.exists() or Image.open(dest).size != (128, 128):
            detail = probe.stderr.decode(errors="replace")[-240:] or "Vulkan 自检没有得到正确尺寸"
            return False, detail
    return True, ""


def prepare_cuda():
    try:
        import torch
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch"], check=True)
        import torch
    if not torch.cuda.is_available():
        raise RuntimeError("当前 Colab 机器没有可用的 CUDA GPU")
    from PIL import Image
    network, device = build_model(MODELS[0])
    result = enhance(network, device, Image.new("RGB", (64, 64)), 2, 64)
    if result.size != (128, 128):
        raise RuntimeError("CUDA 超分自检失败，输出尺寸不正确")


def cuda_probe():
    try:
        prepare_cuda()
        return True, ""
    except Exception as exc:
        return False, str(exc)[-240:]


def selected_backend():
    path = ROOT / "backend"
    if path.is_file():
        name = path.read_text().strip()
        if name in ("vulkan", "cuda"):
            return name
    ok, _detail = vulkan_probe()
    name = "vulkan" if ok else "cuda"
    if name == "cuda":
        prepare_cuda()
    path.write_text(name)
    return name


def job_backend(options):
    backend = options.get("backend")
    path = ROOT / "backends"
    available = json.loads(path.read_text()) if path.is_file() else []
    if backend in ("vulkan", "cuda"):
        if available and backend not in available:
            raise RuntimeError("这台机器不支持所选的超分方式")
        return backend
    return selected_backend()


def process_vulkan(frames, source, output, fps, binary, model, scale, tile, temp, progress, target=0, fit=True):
    first = next(frames, None)
    if first is None:
        raise ValueError("视频没有可解码的画面")
    rotation = getattr(first, "rotation", 0) % 360
    width, height = first.width, first.height
    if rotation in (90, 270):
        width, height = height, width
    scale, filters = output_plan(width, height, model, scale, target, fit)
    filters = {90: "transpose=cclock,", 180: "hflip,vflip,", 270: "transpose=clock,"}.get(rotation, "") + filters
    frames = chain([first], frames)
    command = ["ffmpeg", "-v", "error", "-f", "image2pipe", "-framerate", str(fps),
               "-vcodec", "png", "-i", "pipe:0", "-i", str(source), "-map", "0:v:0",
               "-map", "1:a:0?", "-vf", filters, "-c:v", "libx264",
               "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(output)]
    with (temp / "ffmpeg.log").open("w+") as log:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        decoded, upscaled = Queue(maxsize=2), Queue(maxsize=2)
        errors = []
        stop = threading.Event()

        def put(queue, item):
            while not stop.is_set():
                try:
                    queue.put(item, timeout=0.2)
                    return True
                except Full:
                    pass
            return False

        def take(queue):
            while not stop.is_set():
                try:
                    return queue.get(timeout=0.2)
                except Empty:
                    pass
            return None

        def fail(exc):
            errors.append(exc)
            stop.set()

        def decode():
            try:
                index = 0
                batch = []
                folder = None
                for frame in frames:
                    if folder is None:
                        folder = temp / f"in-{index}"
                        folder.mkdir()
                    name = f"{len(batch):04d}.png"
                    frame.to_image().save(folder / name)
                    batch.append(name)
                    if len(batch) == BATCH:
                        if not put(decoded, (folder, batch)):
                            return
                        index += 1
                        batch, folder = [], None
                if batch:
                    if not put(decoded, (folder, batch)):
                        return
                put(decoded, None)
            except Exception as exc:
                fail(exc)

        def upscale():
            try:
                while True:
                    item = take(decoded)
                    if item is None:
                        put(upscaled, None)
                        return
                    folder, names = item
                    results = temp / folder.name.replace("in-", "out-", 1)
                    results.mkdir()
                    run = subprocess.run(
                        [str(binary), "-i", str(folder), "-o", str(results), "-m", "models",
                         "-n", model, "-s", str(scale), "-t", str(tile), "-g", "0", "-f", "png"],
                        cwd=binary.parent, capture_output=True, timeout=1800)
                    if run.returncode or not all((results / name).is_file() for name in names):
                        detail = run.stderr.decode(errors="replace")[-600:]
                        raise RuntimeError(f"Real-ESRGAN 执行失败，请检查 GPU 的 Vulkan 驱动和显存。{detail}")
                    shutil.rmtree(folder, ignore_errors=True)
                    if not put(upscaled, (results, names)):
                        return
            except Exception as exc:
                fail(exc)

        try:
            workers = [threading.Thread(target=decode), threading.Thread(target=upscale)]
            for worker in workers:
                worker.start()
            count = 0
            while True:
                item = take(upscaled)
                if item is None:
                    break
                results, names = item
                for name in names:
                    with (results / name).open("rb") as image:
                        shutil.copyfileobj(image, encoder.stdin)
                    count += 1
                    progress(count)
                    try:
                        save_preview(results / name, temp)
                    except Exception:
                        pass
                shutil.rmtree(results, ignore_errors=True)
            for worker in workers:
                worker.join()
            if errors:
                raise errors[0]
            if not count:
                raise RuntimeError("超分没有产出画面")
            encoder.stdin.close()
            if encoder.wait(timeout=300) or not count:
                raise BrokenPipeError
        except BrokenPipeError as exc:
            log.seek(0)
            raise RuntimeError("视频编码失败：" + log.read()[-600:]) from exc
        finally:
            stop.set()
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
            if not encoder.stdin.closed:
                encoder.stdin.close()


def work(folder, options):
    import av
    with av.open(str(folder / "input")) as capture:
        stream = capture.streams.video[0]
        fps = stream.average_rate or stream.guessed_rate
        if not fps or not 0 < fps <= 1000:
            raise ValueError("无法读取视频帧率")
        total = stream.frames or int((capture.duration or 0) * fps / av.time_base)

        def update(count):
            temp = folder / "progress.tmp"
            temp.write_text(json.dumps([count, total]))
            temp.replace(folder / "progress")

        target, fit = options.get("target_short", 0), options.get("fit_target", True)
        if job_backend(options) == "vulkan":
            process_vulkan(capture.decode(stream), folder / "input", folder / "result.mp4", fps,
                           install(), options["model"], options["scale"], options["tile"], folder, update,
                           target, fit)
        else:
            network, device = build_model(options["model"])
            process(capture.decode(stream), folder / "input", folder / "result.mp4", fps,
                    network, device, options["model"], options["scale"], options["tile"], folder, update,
                    target, fit)


processes = {}


def control(job, action, value=None):
    folder = ROOT / job
    if action == "write":
        folder.mkdir(exist_ok=True)
        with (folder / "input").open("ab") as file:
            file.write(base64.b64decode(value))
            return file.tell()
    if action == "start":
        with (folder / "error").open("w") as log:
            processes[job] = subprocess.Popen([sys.executable, __file__, str(folder), json.dumps(value)],
                                              stderr=log, start_new_session=True)
        return True
    if action == "status":
        code = processes[job].poll()
        if code is None:
            path = folder / "progress"
            info = {"frames": json.loads(path.read_text()) if path.exists() else [0, 0]}
            try:
                info.update(gpu_stats())
            except Exception:
                pass
            return info
        if code:
            raise RuntimeError((folder / "error").read_text()[-700:] or f"超分进程异常退出 {code}")
        return {"size": (folder / "result.mp4").stat().st_size}
    if action == "preview":
        path = folder / "preview.jpg"
        if not path.is_file():
            return ""
        return base64.b64encode(path.read_bytes()).decode()
    if action == "read":
        with (folder / "result.mp4").open("rb") as file:
            file.seek(value)
            return base64.b64encode(file.read(512 * 1024)).decode()
    if action == "clean":
        child = processes.pop(job, None)
        if child and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        shutil.rmtree(folder, ignore_errors=True)
        return True


if __name__ == "__main__":
    work(Path(sys.argv[1]), json.loads(sys.argv[2]))
