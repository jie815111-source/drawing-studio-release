"""Standalone Real-ESRGAN worker for the dedicated Colab session."""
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


def process(frames, source, output, fps, binary, model, scale, tile, temp, progress, target=0, fit=True):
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
    from PIL import Image
    binary = install()
    with tempfile.TemporaryDirectory() as tmp:
        src, dest = Path(tmp) / "test.png", Path(tmp) / "out.png"
        Image.new("RGB", (64, 64)).save(src)
        probe = subprocess.run([str(binary), "-i", str(src), "-o", str(dest), "-n", MODELS[0],
                                "-s", "2", "-t", "64", "-g", "0"], cwd=binary.parent,
                               capture_output=True, timeout=90)
        if probe.returncode or not dest.exists() or Image.open(dest).size != (128, 128):
            raise RuntimeError("Vulkan 超分自检失败，请检查显卡驱动：" + probe.stderr.decode(errors="replace")[-400:])
    return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()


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

        process(capture.decode(stream), folder / "input", folder / "result.mp4", fps,
                install(), options["model"], options["scale"], options["tile"], folder, update,
                options.get("target_short", 0), options.get("fit_target", True))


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
            return {"frames": json.loads(path.read_text()) if path.exists() else [0, 0]}
        if code:
            raise RuntimeError((folder / "error").read_text()[-700:] or f"超分进程异常退出 {code}")
        return {"size": (folder / "result.mp4").stat().st_size}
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
