# Pills Counter

> Count pills crossing a drawn line on a medical production line (YOLO26n INT8/FP16, shadcn/ui)

![Platform](https://img.shields.io/badge/platform-RK3576-orange)
![RKNN](https://img.shields.io/badge/RKNN-2.3.2-blue)
![UI](https://img.shields.io/badge/UI-React%2019%20%2B%20shadcn%2Fui-61dafb)

[English](README.md) | 中文

在 Rockchip NPU 上实时检测药丸，计数在浏览器中完成：在画面上画一条线，
点击播放，即可看到按方向（A → B / B → A）累加的过线计数。无需云端、无需训练，
全部在板端运行。

![Pills Counter 演示](docs/demo.jpg)

## 快速开始

```sh
python3 app.py               # 监听 http://0.0.0.0:8780
```

在局域网任意机器打开 `http://<板子IP>:8780` 即可。没有包装脚本、也不需要配置
环境变量：`app.py` 会自行设置引擎所需的库路径。若使用发布压缩包：先执行
`tar -xzf pills-counter-rk3576.tar.gz && cd pills-counter-rk3576`。

## 环境准备（每块板一次）

- RK3576 开发板，Ubuntu 26.04 ARM64（或兼容系统），Python 3.10+
- `ffmpeg` / `ffprobe`：用于 clip 探测与缩略图
- 用户加入 `video`、`render` 组（MPP / RGA / DMA-heap / NPU 权限）
- NPU 驱动与 RKNN runtime 2.3.2 兼容

```sh
sudo apt update && sudo apt install -y ffmpeg
sudo usermod -aG video,render "$USER"   # 之后重新登录
sudo cat /sys/kernel/debug/rknpu/version   # 检查 NPU 驱动版本
```

其余部分——引擎二进制、RKNN 运行库、模型与构建好的 UI——均已随仓库附带，
无需编译或下载。

## 运行

```sh
python3 app.py                                    # 默认 0.0.0.0:8780
python3 app.py --port 9000 --bind 127.0.0.1       # 自定义监听
```

上传与分析结果保存在临时目录，随服务进程生命周期存在；
监听为明文 HTTP。

## 使用流程

1. **视频** —— 在 Sources 面板选择内置示例或上传 H.264 MP4（≤ 2 分钟、≤ 100 MB）。
   上传只预览首帧，不会启动推理。
2. **计数线** —— 在画面上拖拽画线。目标中心过线即计数，按方向统计，
   统计范围跟随播放位置。
3. **模型** —— 切换 INT8 / FP16，或下载所选模型的 ZIP（`.rknn` +
   `metadata.yaml`，解压即可配套运行）。
4. **Play & Count** —— 启动一次全新的板端推理。**Stop** 会暂停视频并保留
   已分析帧；拖动进度条、调节置信度都会重新计数，无需重启。

慢精度模型按 `detect_every` 抽帧推理（播放器头部显示），保证播放流畅；
计数算法会对稀疏观测做补偿。

## 模型

| id | 文件 | 精度 | sha256 |
| --- | --- | --- | --- |
| int8 | `pills-rk3576-ca6b7b6` | INT8 | `ca6b7b6f28d09077fb6996ac673670fa11ec74769382ac028e604a3e49ff2cff` |
| fp16 | `pills-rk3576-06fc417` | FP16 | `06fc41713d6b9858118922da257d01e32b8fd956c65c237a5d9c1195c4bdc21e` |

文件名带 7 位内容哈希后缀。模型位于 `model/int8/` 与 `model/fp16/`，各自带
`metadata.yaml`，引擎从模型父目录读取该 sidecar。

## 工作原理

```
浏览器（React UI + 计数） ⇄ HTTP 轮询 ⇄ app.py（标准库 HTTP 服务）
                                          ⇅ stdout 上的 NDJSON
                                     rk-nvr-worker（MPP → RGA → NPU）
```

引擎作为后台子进程按视频时钟节奏推理；浏览器在收到的检测时间线上做过线计数，
因此拖动与回放是确定性的，引擎本身不做任何修改。

## HTTP API

`GET /api/manifest` · `GET /api/clips` · `POST /api/upload?name=…` ·
`DELETE /api/clips?id=…` · `GET /thumbnail.jpg?clip=…` · `GET /video.mp4?clip=…` ·
`POST /api/analyze {clip, model}` · `POST /api/stop` · `GET /api/status?after=N` ·
`GET /api/model?id=…`（ZIP）· `POST /api/sample`（兼容）

## 仓库结构

```
.
├── app.py / live_inference.py   # 启动器 + 引擎监管
├── web/                         # 构建好的 React UI + 示例 clip/封面
├── model/int8/ · model/fp16/    # 各精度 .rknn + metadata.yaml
├── runtime/                     # rk-nvr、rk-nvr-worker、lib/{librknnrt,librga,librockchip_mpp}
├── docs/demo.jpg                # 界面截图
├── manifest.json                # 芯片、runtime、模型、校验和
├── LICENSE.shadcn-ui            # UI 组件的 MIT 许可
└── README.md / README.zh-CN.md
```

`runtime/lib/` 仅包含 Rockchip 相关库（RKNN runtime、RGA、MPP）；
MPP/FFmpeg/编解码依赖由板端系统提供（`sudo apt install ffmpeg`）。

## 实测性能（6 s、960×540 clip、2 个 NPU worker）

| 模式 | INT8 | FP16 |
| --- | --- | --- |
| 在线、跟随视频节奏 | 30 fps 分析 | 7.5 fps 抽帧（每 4 帧） |
| 离线、不限速 | ~53 fps | ~12 fps |
| 单帧推理 | ~34 ms | ~160 ms |

## 从源码构建（可选）

仅用于重建或审计随包引擎——运行演示完全不需要这些。

```sh
git clone https://github.com/Hanzo-Huang/rockchip-yolo-cpp
cd rockchip-yolo-cpp && git checkout ef39867f9c4661c6ad52dd8fc62d99716dd874bc
./nvr cross-build    # 在 x86_64 Ubuntu 主机上交叉编译出 ARM64 包
```

RKNN 运行库来自 `airockchip/rknn-toolkit2` `v2.3.2` 的
`rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so`。

## 常见问题

- **Address already in use** —— 旧服务占用端口：`pkill -f app.py`。
- **/dev/dri 或 dma_heap 权限拒绝** —— 加入 `video,render` 组后重新登录。
- **“requires a Rockchip … board”** —— 包内芯片与当前主机不符。
- **无检测 / 自检失败** —— 检查 NPU 驱动版本，以及 `librknnrt.so` 是否匹配
  （本包为 runtime 2.3.2）。

## 许可

模型权重保留原始许可（Ultralytics YOLO 导出为 AGPL-3.0）。UI 组件：
shadcn/ui（MIT），见 `LICENSE.shadcn-ui`。引擎：
[rockchip-yolo-cpp](https://github.com/Hanzo-Huang/rockchip-yolo-cpp)，版本 `ef39867f9c46`，见上游仓库。
