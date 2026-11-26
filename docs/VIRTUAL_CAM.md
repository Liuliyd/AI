# 虚拟摄像头与直播集成指南

ZapSwap 支持将处理后的实时视频画面直接输出到操作系统底层的**虚拟摄像头 (Virtual Camera)**，从而使任何第三方应用无缝识别为物理摄像头。

适用场景：
- **直播伴侣**：OBS Studio、Bilibili 直播姬、抖音直播伴侣、快手直播伴侣
- **音视频会议**：腾讯会议、钉钉、飞书、Zoom、Microsoft Teams
- **社交互动**：Discord、Telegram 视频通话

---

## 一、各操作系统虚拟摄像头前置配置

### 1. Windows 系统

Windows 用户推荐使用 **OBS Studio 内置虚拟摄像头**：
1. 下载并安装 [OBS Studio](https://obsproject.com/)；
2. 安装 Python 虚拟摄像头库：
   ```bash
   pip install pyvirtualcam
   ```
3. 在 OBS 中点击右下角「启动虚拟摄像机」以注册底层驱动（仅首次需要）。

### 2. Linux (Ubuntu / Debian)

Linux 使用内核模块 `v4l2loopback`：

```bash
# 1. 安装内核模块
sudo apt update
sudo apt install -y v4l2loopback-dkms v4l2loopback-utils

# 2. 挂载虚拟视频设备 (/dev/video20)
sudo modprobe v4l2loopback devices=1 video_nr=20 card_label="ZapSwap Camera" exclusive_caps=1

# 3. 验证设备创建
ls -l /dev/video20
```

### 3. macOS

macOS 用户安装 OBS Studio 后自带虚拟摄像头驱动，直接安装 `pyvirtualcam` 即可自动识别。

---

## 二、启动推流到虚拟摄像头

使用项目内置的 `client/virtual_cam.py`：

```bash
# 基础运行（默认 640x480）
python client/virtual_cam.py --host http://127.0.0.1:8000 --cam 0

# 指定虚拟设备路径 (Linux)
python client/virtual_cam.py --host https://你的域名 --cam 0 --device /dev/video20
```

---

## 三、在直播软件中选取

1. 打开 OBS Studio / B站直播姬 / 腾讯会议；
2. 在视频输入设备列表中，选择 **"ZapSwap Camera"** 或 **"OBS Virtual Camera"**；
3. 此时软件画面中即可看到实时被 AI 替换的人物形象！

---

## 四、音频虚拟声卡路由（同步变声音频）

若希望变声后的声音也同步输入到直播软件：
1. **Windows**：安装免费的 [VB-Audio Cable](https://vb-audio.com/Cable/)，播放端选择 `CABLE Input`，直播伴侣麦克风选择 `CABLE Output`。
2. **macOS**：安装 [BlackHole](https://github.com/ExistentialAudio/BlackHole) 完成音频环回。
3. **Linux**：使用 PulseAudio / PipeWire 虚拟 Sink：
   ```bash
   pactl load-module module-null-sink sink_name=ZapSwapAudio
   ```
