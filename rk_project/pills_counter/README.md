# Pills Counter

> Count pills crossing a drawn line on a medical production line (YOLO26n INT8/FP16, shadcn/ui)

![Platform](https://img.shields.io/badge/platform-RK3576-orange)
![RKNN](https://img.shields.io/badge/RKNN-2.3.2-blue)
![UI](https://img.shields.io/badge/UI-React%2019%20%2B%20shadcn%2Fui-61dafb)

English | [中文](README.zh-CN.md)

Live pill detection on the Rockchip NPU, counted in your browser. Draw a line
on the video, press play, and watch per-direction crossing totals update as
objects move — no cloud, no training, everything on the board.

![Pills Counter demo](docs/demo.jpg)

## Quick start

```sh
python3 app.py               # serves http://0.0.0.0:8780
```

Open `http://<board-ip>:8780` from any machine on the LAN. That's it — no
wrapper script and no environment variables: `app.py` configures the engine's
library path itself. From the release archive, extract first:
`tar -xzf pills-counter-rk3576.tar.gz && cd pills-counter-rk3576`.

## Setup (once per board)

- RK3576 board running Ubuntu 26.04 ARM64 (or compatible), Python 3.10+
- `ffmpeg` / `ffprobe` for clip probing and thumbnails
- Your user in the `video` and `render` groups (MPP / RGA / DMA-heap / NPU access)
- NPU driver compatible with RKNN runtime 2.3.2

```sh
sudo apt update && sudo apt install -y ffmpeg
sudo usermod -aG video,render "$USER"   # log out and back in afterwards
sudo cat /sys/kernel/debug/rknpu/version   # sanity-check the NPU driver
```

Everything else — engine binaries, RKNN runtime, models and the built UI —
ships in this repository. There is nothing to compile or download.

## Run

```sh
python3 app.py                                    # default 0.0.0.0:8780
python3 app.py --port 9000 --bind 127.0.0.1       # custom listener
```

Uploads and results live in a temporary directory for the server's lifetime;
the listener is plain HTTP.

## Using the demo

1. **Video** — pick the built-in demo or upload an H.264 MP4 (≤ 2 min, ≤ 100 MB)
   from the Sources panel. Uploads only preview the first frame.
2. **Counting line** — drag on the video. Objects count when their center
   crosses the line, per direction (A → B / B → A), up to the playback position.
3. **Model** — switch INT8 / FP16, or download the selected model as a ZIP
   (`.rknn` + `metadata.yaml`, ready to run side by side).
4. **Play & Count** — fresh on-device run. **Stop** pauses the video and keeps
   the frames analyzed so far; seeking and the confidence slider recompute
   counts without restarting.

Slow precisions sample frames (`detect_every`, shown in the player header) so
playback stays fluent; counting compensates for the sparser observations.

## Models

| id | artifact | precision | sha256 |
| --- | --- | --- | --- |
| int8 | `pills-rk3576-ca6b7b6` | INT8 | `ca6b7b6f28d09077fb6996ac673670fa11ec74769382ac028e604a3e49ff2cff` |
| fp16 | `pills-rk3576-06fc417` | FP16 | `06fc41713d6b9858118922da257d01e32b8fd956c65c237a5d9c1195c4bdc21e` |

Names carry a 7-char content-hash suffix. Models live in `model/int8/` and
`model/fp16/`, each with its own `metadata.yaml`, which the engine reads from
the model's parent path.

## How it works

```
browser (React UI + counting)  ⇄ HTTP polls ⇄  app.py (stdlib server)
                                                   ⇅ NDJSON over stdout
                                          rk-nvr-worker (MPP → RGA → NPU)
```

The engine runs as a background child process paced to the video clock; the
browser counts crossings over the received detection timeline, so seeking and
replay are deterministic and the engine stays unmodified.

## HTTP API

`GET /api/manifest` · `GET /api/clips` · `POST /api/upload?name=…` ·
`DELETE /api/clips?id=…` · `GET /thumbnail.jpg?clip=…` · `GET /video.mp4?clip=…` ·
`POST /api/analyze {clip, model}` · `POST /api/stop` · `GET /api/status?after=N` ·
`GET /api/model?id=…` (ZIP) · `POST /api/sample` (compatibility)

## Repository layout

```
.
├── app.py / live_inference.py   # launcher + engine supervisor
├── web/                         # built React UI + sample clip/poster
├── model/int8/ · model/fp16/    # .rknn + metadata.yaml per precision├── runtime/                     # rk-nvr, rk-nvr-worker, lib/{librknnrt,librga,librockchip_mpp}
├── docs/demo.jpg                # UI screenshot
├── manifest.json                # chip, runtime, models, checksums
├── LICENSE.shadcn-ui            # MIT license of the UI components
└── README.md / README.zh-CN.md
```

`runtime/lib/` ships only the Rockchip libraries (RKNN runtime, RGA, MPP);
MPP/FFmpeg/codec dependencies come from the board image (`sudo apt install ffmpeg`).

## Measured performance (6 s, 960×540 clip, 2 NPU workers)

| mode | INT8 | FP16 |
| --- | --- | --- |
| live, paced to video | 30 fps analytics | 7.5 fps sampled (every 4th frame) |
| offline, unpaced | ~53 fps | ~12 fps |
| per-frame inference | ~34 ms | ~160 ms |

## Building from source (optional)

Only for rebuilding or auditing the bundled engine — running the demo needs
none of this.

```sh
git clone https://github.com/Hanzo-Huang/rockchip-yolo-cpp
cd rockchip-yolo-cpp && git checkout ef39867f9c4661c6ad52dd8fc62d99716dd874bc
./nvr cross-build    # on an x86_64 Ubuntu host; produces the ARM64 bundle
```

The RKNN runtime library comes from
`airockchip/rknn-toolkit2` `v2.3.2` → `rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so`.

## Troubleshooting

- **Address already in use** — an old server holds the port: `pkill -f app.py`.
- **Permission denied on /dev/dri or dma_heap** — join `video,render`, re-login.
- **“requires a Rockchip … board”** — the bundle's chip doesn't match the host.
- **No detections / self-test fails** — check the NPU driver version and that
  `librknnrt.so` matches it (runtime 2.3.2 here).

## License

Model weights retain their original license (Ultralytics YOLO exports are
AGPL-3.0). UI components: shadcn/ui (MIT), see `LICENSE.shadcn-ui`. Engine:
[rockchip-yolo-cpp](https://github.com/Hanzo-Huang/rockchip-yolo-cpp) at `ef39867f9c46` — see upstream.
