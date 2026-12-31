# AutoMix v0.7 训练架构与全量训练指南

本指南说明 AutoMix 如何从“笼统的 24 维能量摘要”升级到 **声学 + 音色 + 和声冲突序列模型（`TemporalDJNet`）+ 可微调音台（`DifferentiableStemMixer`）**，并给出从本地极速微调到云端全量训练的完整方案。

---

## 一、输入特征升级：`32 × 48` 逐时间步声学与和声序列

每段过渡被等分成 `T = 32` 个时间步，每步包含 **`48` 维高信息量特征**（见 [features.py](file:///D:/AutoMix/src/automix/features.py)）：

| 维度区间 | 特征内容 | 解决什么问题 |
| :--- | :--- | :--- |
| `0..15` | Track A 四轨（`drums / bass / other / vocals`）各 4 维：`RMS`、对数频谱质心 `Centroid`、频谱平坦度 `Flatness`、瞬态通量 `Onset` | 区分温暖铺底 Pad vs 刺耳高频 Lead、清唱长尾人声 vs 密集说唱、底鼓稀疏 vs 滚奏密集 |
| `16..31` | Track B 四轨同样 4×4 维声学与音色特征 | 让模型真正“听懂”两首歌每一小节分别有什么乐器、亮不亮、密不密 |
| `32` | `harmonic_sim`（12 维 Chroma 余弦相似度） | 判断当前拍两首歌的和弦是否和谐 |
| `33` | `semitone_clash`（±1 半音相邻音冲突度） | 精准发现哪几小节会“撞音”，提示模型早切/让位 |
| `34..36` | `band_clash`（低/中/高三频段重叠能量） | 指导动态 EQ 与低频互换时机 |
| `37..47` | 过渡进度 `progress`、4/8 小节乐句边界标记、BPM、调性兼容分、响度差、重叠小节数 | 保证模型尊重 DJ 乐句规律（Phrase-aligned） |

此外，`features.py` 还提供了 `extract_full_mel_pair()`（`8 × 64 × 128` 对数梅尔频谱图），可直接用于后续云端大模型全量训练。

---

## 二、模型架构：`TemporalDJNet`（膨胀 1D-CNN + Transformer）

定义在 [learner.py](file:///D:/AutoMix/src/automix/learner.py)：
1. **输入投影 + 可学习位置编码**（`48 → d_model`）；
2. **3 层多尺度膨胀残差 1D-CNN**（`dilation = 1, 2, 4`，同时捕捉相邻 1 小节细节与 8 小节乐句走势）；
3. **Transformer Encoder**（自注意力机制建模“Track A 退到哪一步时 Track B 刚好该进哪一轨”）；
4. **序列曲线头** → 直接输出 `10 × 32` 控制曲线（`a/b` 4 轨音量 + `a_hpf` + `a_echo`），并附带平滑正则与 `meta` 头（建议重叠小节数与 Cue 偏移）。

---

## 三、三档训练方案对比

| 档位 | 模型规模 | 适用数据 | 推荐硬件与耗时 | 启动方式 |
| :--- | :--- | :--- | :--- | :--- |
| **1. `fast` 极速微调** | `d_model=96, 2L, 4H`（~0.2M 参数） | 网页工作台 1~20 条个人示范 | 本地 **RTX 5060 8GB**（约 **1~3 秒**） | 网页 Tab 2 点击 **「保存并立即训练」** |
| **2. `full` 本地全量** | `d_model=256, 6L, 8H`（~5M 参数，含 `bfloat16` 混合精度 + 余弦退火） | 50~500 条示范 + Mixtape 逆向样本 | 本地 **RTX 5060 8GB**（几分钟） | `automix train --profile full --epochs 600` |
| **3. 云端大规模 Audio-Loss 全量训练** | `TemporalDJNet-Full` 或 **Mel-CNN + Diffusion** + `DifferentiableStemMixer` + `MultiResolutionSTFTLoss` | 500~5000+ 段真实 DJ Mixtape 接歌（如 Lane 8 / Anjunadeep / Boiler Room） | 租用 **RTX 4090 / A100**（`24GB~80GB` 显存，约 1~4 小时） | 配合下一步的 Mixtape 逆向提取管线导出数据集后上云跑 |

命令行示例（确保缓存目录在 D 盘）：
```powershell
$env:TMP='D:\AutoMix\.cache\tmp'; $env:TEMP='D:\AutoMix\.cache\tmp'
$env:TORCH_HOME='D:\AutoMix\.cache\torch'; $env:HF_HOME='D:\AutoMix\.cache\hf'
D:\AutoMix\.venv\Scripts\automix.exe train --profile full --epochs 600 --batch-size 16
```

---

## 四、可微调音台（已就绪，对接你的 1 小时 Lane 8 混音！）

[diff_mixer.py](file:///D:/AutoMix/src/automix/diff_mixer.py) 已实现并单元测试通过：
- `DifferentiableStemMixer`：纯 PyTorch GPU 可微调音台（支持 FFT 软高通滤波、节拍同步 Echo Out、防双底鼓高通）；
- `MultiResolutionSTFTLoss`：在 `(512, 1024, 2048)` 多尺度频谱上直接对比“混出来的声音”与“真实 DJ 混音”；
- `fit_curves_to_target_mix(stems_a, stems_b, target_mix, sr, bpm_a)`：给定原曲 A/B 的分轨 + 一段真实 DJ 混音，反向梯度优化出人类 DJ 当时推拉 10 条旋钮的真实曲线，直接变成高质量训练标签！

### 下一步接入 Lane 8 1 小时 Mixtape 的流程：
1. 你提供 **1 小时 Lane 8 混音音频文件**（以及其中用到的若干首原曲 A/B，或我们先做结构切分定位所有过渡点）；
2. 自动把 Mixtape 对齐到原曲，切出每处接歌区间并跑 Demucs 分轨；
3. 调用 `fit_curves_to_target_mix` 在 RTX 5060 上反推出 **Lane 8 的真实 10 轨旋钮曲线**，同时提取 `(32, 48)` 声学/和声序列写入数据集；
4. 用 `automix train --profile full` 训练出真正带着 **Lane 8 审美与手法** 的 AI DJ 模型！
