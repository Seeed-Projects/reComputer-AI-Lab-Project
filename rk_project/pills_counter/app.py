"""Analyze H.264 clips on the board and replay person detections in the browser."""
import argparse
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from live_inference import detect

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
SAMPLE = WEB / "sample.mp4"
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
MAX_UPLOAD = 100 * 1024 * 1024
MODELS = MANIFEST.get("models") or [{
    "id": MANIFEST["precision"], "precision": MANIFEST["precision"],
    "file": "model.rknn", "name": MANIFEST["model"], "sha256": MANIFEST["model_sha256"],
}]


def probe_clip(source):
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,start_time,width,height:format=duration",
        "-of", "json", str(source),
    ], text=True, timeout=12)
    info = json.loads(probe)
    stream = next(iter(info.get("streams", [])), {})
    duration = float(info.get("format", {}).get("duration", 0))
    if stream.get("codec_name") != "h264" or not 0 < duration <= 120:
        raise ValueError("Choose an H.264 MP4 clip of up to 2 minutes.")
    if int(stream["width"]) * int(stream["height"]) > 3840 * 2160:
        raise ValueError("Choose a clip at 4K resolution or smaller.")
    return duration, int(stream["width"]), int(stream["height"])


def check_board():
    compatible = Path("/proc/device-tree/compatible")
    if not compatible.exists() or f"rockchip,{MANIFEST['chip']}".encode() not in compatible.read_bytes().split(b"\0"):
        raise RuntimeError(f"This bundle requires a Rockchip {MANIFEST['chip'].upper()} board.")


def analyze(source, folder, self_test=False):
    duration, width, height = probe_clip(source)
    config = {
        "model": str(ROOT / "model" / MODELS[0]["file"]), "output": str(folder / "output"),
        "preprocess": "rga", "verify_io": self_test, "inference_workers": 0,
        "lossless_analytics": True, "confidence": 0.35, "nms_iou": 0.45,
        "channels": [{"id": "video", "uri": str(source)}],
    }
    config_path = folder / "inference.json"
    config_path.write_text(json.dumps(config))
    env = {**os.environ, "LD_LIBRARY_PATH": str(ROOT / "runtime/lib")}
    result = subprocess.run([str(ROOT / "runtime/rk-nvr"), str(config_path)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", timeout=240)
    (folder / "engine.log").write_text(result.stdout)
    messages = []
    for line in result.stdout.splitlines():
        if line.startswith("{"):
            try:
                messages.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if result.returncode:
        error = next((msg["message"] for msg in messages if msg.get("event") == "error"), None)
        raise RuntimeError(error or result.stdout[-500:] or "The inference engine exited unsuccessfully.")
    detector = next(msg["detector"] for msg in messages if msg.get("event") == "channel_started")
    runtime = detector["runtime"].split()[0]
    if runtime != MANIFEST["runtime"]:
        raise RuntimeError(f"Expected RKNN runtime {MANIFEST['runtime']}; loaded {runtime}.")
    summary = next((folder / "output").glob("session-*/video/summary.json"))
    frames = []
    verified_io = False
    first_pts = None
    with summary.with_name("detections.jsonl").open() as handle:
        for line in handle:
            frame = json.loads(line)
            if first_pts is None:
                first_pts = frame["pts_us"]
            verified_io |= bool((frame.get("io_verification") or {}).get("passed"))
            frames.append({
                "time": max(0, round((frame["pts_us"] - first_pts) / 1_000_000, 6)),
                "people": [item for item in frame["detections"]
                           if item["class_id"] == MANIFEST.get("class_id", MANIFEST.get("person_class", 0))],
            })
    frames.sort(key=lambda frame: frame["time"])
    if not frames:
        raise RuntimeError("The engine returned no inference frames.")
    peak = max(frames, key=lambda frame: len(frame["people"]))
    if self_test and (len(frames) < 30 or not verified_io):
        raise RuntimeError("The sample must process at least 30 frames and pass the DMA input check.")
    if self_test and MANIFEST.get("expect_sample_detection", True) and not peak["people"]:
        raise RuntimeError("The pretrained model must detect the selected class in the sample.")
    performance = json.loads(summary.read_text())
    return {
        "chip": MANIFEST["chip"], "toolkit": MANIFEST["toolkit"], "runtime": runtime,
        "driver": detector["driver"], "preprocess": detector["preprocess"], "dma_input": detector["input_api"],
        "postprocess": detector["postprocessor"], "precision": MANIFEST["precision"],
        "dma_verified": verified_io, "frames": len(frames), "peak_people": len(peak["people"]),
        "class_name": MANIFEST.get("class_name", "person"),
        "peak_time": peak["time"], "duration": duration, "width": width, "height": height,
        "inference_ms": round(performance["inference_avg_ms"], 2),
        "analytics_fps": round(performance["analytics_fps"], 2),
        "decoded": performance["decoded"], "queue_drops": performance["queue_drops"],
        "inference_workers": detector["inference_workers"], "timeline": frames,
    }


class App:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.lock = threading.Lock()
        self.status = {"state": "idle"}
        self.video = SAMPLE
        self.current_folder = None
        self.uploads = self.directory / "uploads"
        self.uploads.mkdir()
        self.clips = {"sample": {"id": "sample", "name": "Built-in demo", "path": SAMPLE}}
        self.worker = None
        self.stopping = False

    def register_upload(self, name, body):
        ident = uuid.uuid4().hex[:12]
        path = self.uploads / f"{ident}.mp4"
        path.write_bytes(body)
        try:
            duration, width, height = probe_clip(path)
        except (ValueError, subprocess.SubprocessError, KeyError, json.JSONDecodeError):
            path.unlink(missing_ok=True)
            raise ValueError("Choose an H.264 MP4 clip of up to 2 minutes at 4K or smaller.")
        clip = {"id": ident, "name": name or f"Upload {ident[:6]}", "path": path,
                "duration": duration, "width": width, "height": height}
        thumb = self.uploads / f"{ident}.jpg"
        try:
            subprocess.run([
                "ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1",
                "-vf", "scale=480:-2", "-q:v", "3", "-y", str(thumb),
            ], check=True, capture_output=True, timeout=20)
        except (subprocess.SubprocessError, OSError):
            thumb.unlink(missing_ok=True)
        with self.lock:
            self.clips[ident] = clip
        return {key: clip[key] for key in ("id", "name", "duration", "width", "height")}

    def delete_clip(self, ident):
        if ident == "sample":
            raise ValueError("The built-in demo cannot be deleted.")
        with self.lock:
            clip = self.clips.get(ident)
            if clip is None:
                raise FileNotFoundError(ident)
            if self.status["state"] == "running" and self.video == clip["path"]:
                raise ValueError("This clip is being analyzed. Wait for the run to finish.")
            del self.clips[ident]
        clip["path"].unlink(missing_ok=True)
        (self.uploads / f"{ident}.jpg").unlink(missing_ok=True)
        return self.clip_list()

    def thumbnail(self, ident):
        if ident == "sample":
            return WEB / "sample.jpg"
        with self.lock:
            if ident not in self.clips:
                raise FileNotFoundError(ident)
        return self.uploads / f"{ident}.jpg"

    def clip_list(self):
        with self.lock:
            return [{key: clip[key] for key in ("id", "name") if key in clip}
                    for clip in self.clips.values()]

    def start(self, source, folder, model):
        previous = self.current_folder
        self.current_folder = folder
        self.video = source
        self.worker = None
        self.stopping = False
        self.status = {"state": "running", "id": folder.name}
        if previous:
            shutil.rmtree(previous, ignore_errors=True)
        threading.Thread(target=self.process, args=(source, folder, model), daemon=True).start()

    def process(self, source, folder, model):
        timeline = []
        result = None
        total_ms = 0

        def on_frame(frame, dimensions, inference_ms, elapsed):
            nonlocal result, total_ms
            frame["people"] = frame.pop("detections")
            with self.lock:
                timeline.append(frame)
                total_ms += inference_ms
                count = len(frame["people"])
                if result is None:
                    result = {**dimensions, "peak_people": count, "peak_time": frame["time"],
                              "timeline": timeline}
                if count > result["peak_people"]:
                    result.update(peak_people=count, peak_time=frame["time"])
                result.update(frames=len(timeline), inference_ms=round(total_ms / len(timeline), 2),
                              analytics_fps=round(len(timeline) / max(elapsed, 0.001), 2))
                self.status["result"] = result

        try:
            def register(worker):
                with self.lock:
                    self.worker = worker
                    if self.stopping:
                        worker.terminate()

            detect(ROOT, MANIFEST, source, folder, on_frame, model, register=register)
            if result is None:
                raise RuntimeError("The worker produced no detections data.")
            with self.lock:
                self.status["state"] = "stopped" if self.stopping else "done"
                self.worker = None
        except Exception as error:
            with self.lock:
                self.worker = None
                if self.stopping and result is not None:
                    self.status["state"] = "stopped"
                else:
                    self.status = {"state": "failed", "error": str(error)}
        finally:
            shutil.rmtree(folder / "output", ignore_errors=True)

    def stop(self):
        with self.lock:
            if self.status["state"] != "running":
                raise ValueError("No analysis is running.")
            self.stopping = True
            if self.worker is not None:
                self.worker.terminate()

    def snapshot(self, after):
        with self.lock:
            state = self.status.copy()
            if "result" not in state:
                return state
            result = state["result"].copy()
            timeline = result["timeline"]
            result["timeline"] = timeline[after:]
            return {**state, "result": result}


class Handler(BaseHTTPRequestHandler):
    def json(self, value, status=200):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def file(self, path, download_name=None):
        with path.open("rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            start, end = 0, size - 1
            request = self.headers.get("Range")
            if request:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", request)
                suffix = re.fullmatch(r"bytes=-(\d+)", request)
                if match:
                    start = int(match[1])
                    end = min(end, int(match[2])) if match[2] else end
                elif suffix and int(suffix[1]) > 0:
                    start = max(0, size - int(suffix[1]))
                else:
                    return self.send_error(416)
                if not 0 <= start <= end:
                    return self.send_error(416)
            self.send_response(206 if request else 200)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            if request:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            handle.seek(start)
            while start <= end:
                chunk = handle.read(min(65536, end - start + 1))
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                start += len(chunk)

    def do_GET(self):
        route = urlsplit(self.path).path
        query = parse_qs(urlsplit(self.path).query)
        app = self.server.app
        if route == "/api/manifest":
            return self.json(MANIFEST)
        if route == "/api/clips":
            return self.json(app.clip_list())
        if route == "/thumbnail.jpg":
            try:
                return self.file(app.thumbnail(query.get("clip", ["sample"])[0]))
            except (FileNotFoundError, OSError):
                return self.send_error(404)
        if route == "/api/model":
            ident = query.get("id", [MODELS[0]["id"]])[0]
            model = next((item for item in MODELS if item["id"] == ident), None)
            if model is None:
                return self.json({"error": "Unknown model."}, 404)
            # Ship the model together with its sidecar: the engine reads
            # metadata.yaml from the model's parent directory.
            model_path = ROOT / "model" / model["file"]
            base = model["name"]
            try:
                buffer = io.BytesIO()
                with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
                    archive.write(model_path, base + ".rknn")
                    archive.write(model_path.parent / "metadata.yaml", "metadata.yaml")
            except FileNotFoundError:
                return self.send_error(404)
            body = buffer.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Disposition", f'attachment; filename="{base}.zip"')
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return
        if route == "/api/status":
            try:
                after = max(0, int(query.get("after", ["0"])[0]))
            except ValueError:
                return self.json({"error": "Invalid frame cursor."}, 400)
            return self.json(app.snapshot(after))
        if route == "/video.mp4":
            clip_id = query.get("clip", [None])[0]
            if clip_id is not None:
                with app.lock:
                    clip = app.clips.get(clip_id)
                if clip is None:
                    return self.send_error(404)
                source = clip["path"]
            else:
                source = app.video
            try:
                return self.file(source)
            except FileNotFoundError:
                return self.send_error(404)
        files = {"/": "index.html", "/sample.jpg": "sample.jpg"}
        if route in files:
            path = WEB / files[route]
        elif re.fullmatch(r"/assets/[A-Za-z0-9_-][A-Za-z0-9_.-]*\.[A-Za-z0-9]+", route):
            path = WEB / route.lstrip("/")
        else:
            return self.send_error(404)
        try:
            return self.file(path)
        except FileNotFoundError:
            return self.send_error(404)

    do_HEAD = do_GET

    def do_POST(self):
        route = urlsplit(self.path).path
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self.json({"error": "Use the application origin."}, 403)
        app = self.server.app
        if route == "/api/stop":
            try:
                app.stop()
            except ValueError as error:
                return self.json({"error": str(error)}, 409)
            return self.json({"state": "stopping"}, 202)
        if route not in ("/api/sample", "/api/upload", "/api/analyze"):
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return self.send_error(400)
        if route == "/api/upload":
            # Uploads only register the clip; inference starts on /api/analyze.
            if not 0 < size <= MAX_UPLOAD or self.headers.get_content_type() != "application/octet-stream":
                return self.json({"error": "Upload an MP4 file of up to 100 MB."}, 400)
            name = parse_qs(urlsplit(self.path).query).get("name", [""])[0][:120]
            body = bytearray()
            while size:
                chunk = self.rfile.read(min(size, 65536))
                if not chunk:
                    return self.send_error(400)
                body += chunk
                size -= len(chunk)
            try:
                return self.json(app.register_upload(name, bytes(body)), 201)
            except ValueError as error:
                return self.json({"error": str(error)}, 400)
        if route == "/api/analyze":
            if not 0 < size <= 4096 or self.headers.get_content_type() != "application/json":
                return self.json({"error": "Expected a JSON request."}, 400)
            try:
                request = json.loads(self.rfile.read(size))
            except json.JSONDecodeError:
                return self.json({"error": "Expected a JSON request."}, 400)
            if not isinstance(request, dict):
                return self.json({"error": "Expected a JSON object."}, 400)
            clip_id = request.get("clip", "sample")
            model_id = request.get("model", MODELS[0]["id"])
        else:  # /api/sample kept for compatibility
            clip_id, model_id = "sample", MODELS[0]["id"]
        model = next((item for item in MODELS if item["id"] == model_id), None)
        if model is None:
            return self.json({"error": "Unknown model."}, 400)
        with app.lock:
            if app.status["state"] == "running":
                return self.json({"error": "An analysis is already running."}, 409)
            clip = app.clips.get(clip_id)
            if clip is None:
                return self.json({"error": "Unknown clip."}, 400)
            folder = Path(tempfile.mkdtemp(dir=app.directory))
            app.start(clip["path"], folder, model)
        self.json({"state": "running"}, 202)

    def do_DELETE(self):
        url = urlsplit(self.path)
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self.json({"error": "Use the application origin."}, 403)
        if url.path != "/api/clips":
            return self.send_error(404)
        ident = parse_qs(url.query).get("id", [""])[0]
        try:
            return self.json(self.server.app.delete_clip(ident))
        except FileNotFoundError:
            return self.json({"error": "Unknown clip."}, 404)
        except ValueError as error:
            return self.json({"error": str(error)}, 409)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--bind", default="0.0.0.0")
    args = parser.parse_args()
    check_board()
    with tempfile.TemporaryDirectory(prefix="people-counter-") as directory:
        if args.self_test:
            result = analyze(SAMPLE, Path(directory), self_test=True)
            result.pop("timeline")
            report = json.dumps(result, indent=2)
            if args.report:
                args.report.write_text(report + "\n")
            print(report)
        else:
            with ThreadingHTTPServer((args.bind, args.port), Handler) as server:
                server.app = App(directory)
                print(f"{MANIFEST['name']} is listening on http://{args.bind}:{server.server_port}", flush=True)
                if args.bind == "0.0.0.0":
                    print(f"Open http://BOARD_IP:{server.server_port} using this board's LAN IP.", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass


if __name__ == "__main__":
    main()
