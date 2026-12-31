# AutoMix

独立、本地运行的 AI DJ 音乐分析与自动接歌引擎（不依赖 Serato 或其他第三方 DJ 软件）。

A standalone local AI DJ audio analysis and transition engine designed for electronic music, built to evolve from a fast CLI audition tool (`v0.1`) into an interactive desktop music player (`v0.5`–`v1.0`).

## Directory Layout / 目录结构

```text
D:\AutoMix\
├── src\automix\        # 核心包：IO、分析、排歌规划、DSP、混音、CLI
├── tests\              # 自动化测试（含合成电音测试集生成器）
├── tracks\             # 把你想测试的本地电音（MP3/FLAC/WAV/M4A）放到这里
├── outputs\            # 自动生成的混音结果与 JSON 报告
└── references\         # 开源参考项目（beat_this / DJtransGAN / automix，不参与 v0.1 安装）
```

## Quickstart / 快速上手

```powershell
# 1. 激活虚拟环境（或直接调用 .venv\Scripts\automix.exe）
.\.venv\Scripts\Activate.ps1

# 2. 分析本地曲目（BPM、Beatgrid、Camelot 调性、进出歌乐句点、响度）
automix analyze tracks\

# 3. 自动排歌并导出完整混音
automix mix tracks\ -o outputs\mix.wav

# 4. 快速试听模式（只导出每段过渡前后 16 秒 + 过渡本身，方便 DJ 挑刺）
automix mix tracks\ -o outputs\preview.wav --preview-only

# 5. 指定接歌手法与重叠小节数
automix mix tracks\song1.mp3 tracks\song2.mp3 -o outputs\test.wav --style bass_swap --bars 16
automix mix tracks\song1.mp3 tracks\song2.mp3 -o outputs\echo.wav --style hpf_echo_out --bars 8
automix mix tracks\song1.mp3 tracks\song2.mp3 -o outputs\long.wav --style smooth_long --bars 32
```

支持的参数：
- `--style auto|bass_swap|hpf_echo_out|smooth_long`：接歌手法（默认 `auto`）
- `--bars N`：重叠小节数（可选，默认按手法和曲目长度自动决定）
- `--no-reorder`：保持传入顺序，不按 BPM / Camelot 调性自动重排
- `--preview-only`：仅导出每处过渡前后 16 秒的试听片段

## Roadmap / 路线图

- **v0.1（当前）**：零训练本地分析 + 独立 3 段 EQ Bass Swap / HPF Echo Out / Smooth Long 混音引擎 + CLI 试听工具
- **v0.2**：接入 `beat_this`（RTX 5060 CUDA）提升复杂节奏/Breakbeat 节拍网格精度 + 局部过渡区 `Demucs` 分轨
- **v0.5**：FastAPI + Web 前端本地交互播放器（拖入歌单、波形与接歌状态实时可视化、后台预计算过渡）
- **v1.0**：可插拔“DJ 大脑”（LLM 或轻量风格模型模仿个人接歌习惯）+ 独立桌面端打包
