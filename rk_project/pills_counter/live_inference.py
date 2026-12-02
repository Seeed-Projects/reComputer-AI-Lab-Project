"""Run the Rockchip worker at the video's playback rate."""
import json
import math
import os
import subprocess
import threading
from time import monotonic


def detect(root, manifest, source, folder, on_frame, model=None, register=None):
    model = model or (manifest.get("models") or [
        {"file": "model.rknn", "precision": manifest["precision"],
         "name": manifest.get("model", "model")}])[0]
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate:format=duration", "-of", "json", str(source),
    ], text=True, timeout=12)
    info = json.loads(probe)
    stream = next(iter(info.get("streams", [])), {})
    duration = float(info.get("format", {}).get("duration", 0))
    if stream.get("codec_name") != "h264" or not 0 < duration <= 120:
        raise ValueError("Choose an H.264 MP4 clip of up to 2 minutes.")
    if stream["width"] * stream["height"] > 3840 * 2160:
        raise ValueError("Choose a clip at 4K resolution or smaller.")
    # Skip frames so slow precisions keep up with the source clock: the video
    # stays fluent while analytics arrive at a sustainable rate.
    num, _, den = (stream.get("avg_frame_rate") or "30/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 30.0
    target = 30 if model["precision"] == "int8" else 8
    every = max(1, math.ceil(fps / target))
    config = {
        "id": "video", "run_id": folder.name, "source_type": "file",
        "uri": str(source), "output": str(folder / "output"), "recording": False,
        "model": str(root / "model" / model["file"]), "preprocess": "rga",
        "inference_workers": 0, "confidence": 0.10, "nms_iou": 0.45,
        "detect_every": every,
    }
    config_path = folder / "live.json"
    config_path.write_text(json.dumps(config))
    env = {**os.environ, "LD_LIBRARY_PATH": str(root / "runtime/lib")}
    dimensions = {"duration": duration, "width": stream["width"], "height": stream["height"],
                  "precision": model["precision"], "model": model.get("name", "model"),
                  "detect_every": every}
    class_id = manifest.get("class_id", manifest.get("person_class", 0))
    first_pts = None
    error = None
    ended = False
    started = monotonic()
    stopped = False
    with subprocess.Popen([str(root / "runtime/rk-nvr-worker"), str(config_path)], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as worker, (folder / "engine.log").open("w") as log:
        if register:
            register(worker)
        timeout = threading.Timer(duration + 45, worker.kill)
        timeout.start()
        try:
            for line in worker.stdout:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    log.write(line)
                    continue
                if event.get("type") == "state":
                    stopped = event.get("state") == "stopped" or stopped
                    ended = event.get("state") in ("ended", "stopped") or ended
                    error = event.get("error") or error
                elif event.get("type") == "detections":
                    pts = event["pts_us"]
                    if first_pts is None:
                        first_pts = pts
                    frame = {
                        "time": max(0, round((pts - first_pts) / 1_000_000, 6)),
                        "detections": [item for item in event["detections"] if item["class_id"] == class_id],
                    }
                    on_frame(frame, dimensions, float(event.get("inference_ms", 0)), monotonic() - started)
            code = worker.wait()
        finally:
            timeout.cancel()
            if worker.poll() is None:
                worker.kill()
    if code or not ended:
        raise RuntimeError(error or "The live inference worker did not finish.")
    return "stopped" if stopped else "ended"
