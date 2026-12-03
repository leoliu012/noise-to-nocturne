# 给 Leo 的说明（中文）

这份说明帮你弄懂自己负责的部分，方便组内讲解和期末 Q&A。课程要求每个人都能解释项目里的每一部分，建议你把下面每一节都对着代码读一遍。

## 1. 你负责什么、不负责什么

- **你负责**：GUI（Gradio 界面）、UX、具身 agent（电脑听用户的声音，再用扬声器放出生成的钢琴）。
- **组员负责**：扩散模型（U-Net、DDPM 采样、噪声调度）、GMM 基线、梅尔谱处理和声码器。
- **两边的接口**：`nocturne/model_api.py` 里的 `PianoModel`。模型组只要实现一个方法：

  ```python
  generate(recording, strength, seed, progress) -> ModelOutput(audio, mel, info)
  ```

  `recording` 是录音（`None` 表示从零生成），`strength` 就是滑块值 1 − ᾱ(t₀)，`seed` 保证结果可复现。
  `progress` 用来更新进度条和实时预览；用户按 Stop 时它会抛出 `Cancelled`，让生成停下来。

不加 `--model` 时，`standin.py` 里的占位模型让整套软件不用权重也能跑起来：它用 pYIN 追踪旋律，再用简单的合成器发声，**不是扩散模型**，界面上会一直显示黄色警告。

## 2. 一次生成的完整流程（`engine.py` 里的 `Studio.generate`）

1. 读入录音：转单声道、重采样到模型的采样率、截到模型能接受的长度（`max_input_seconds`）。太短或者几乎没声音时，当成“没有录音”处理。
2. （可选）旋律路线：哼唱或口哨先用 pYIN 追踪音高，变成干净的正弦波旋律，再交给模型。这是 proposal 第 7 节提到的第二条路线。
3. 调用 `model.generate(...)`。
4. 计算 chroma 相似度：逐帧比较输入和输出的 12 个音级能量，1 表示音符完全一样。它就是实验里“忠实度”指标的实时版本。
5. 输出统一响度后播放，同时画出两张梅尔谱，并把输入、输出和参数存到 `sessions/` 文件夹。这些录音以后可以直接放进实验的输入集。

## 3. 界面（`app.py`）

- **第 1 步：Your sound**：录音或上传，也可以留空（留空就从零生成）。下面有几个示例声音。
- **第 2 步：Freedom**：强度滑块。读数显示“噪声替换了多少信号功率”，以及对应的 t₀（数值由模型的 `describe_strength` 提供）。预设按钮 0.1/0.3/0.5/0.7/0.9/0.99 对应实验里的 ᾱ = 0.9…0.01，最后一个按钮是从零生成。
- **种子**：留空就随机，结果里会显示用的是哪个种子，填回去就能复现。
- **第 3 步：Result**：左边是你的声音，右边是生成的钢琴，各配一张梅尔谱。生成过程中右边的梅尔谱会实时更新，可以看到钢琴从噪声里慢慢出现。
- **扬声器**：勾选 “Play the result on this computer's speaker” 后，结果直接从运行程序的电脑扬声器播放。这就是 GUI 里的具身 agent。
- **其他标签页**：Compare（同一个种子下扩散模型和 GMM 基线并排对比）、Precomputed samples（预先生成好的样本，可以立即播放）、How it works（说明）。

实现上有一个要点：生成放在后台线程里跑，界面用 generator 不断 `yield` 进度和预览图。这样才能一边生成一边更新界面，也才能中途停止。

## 4. Agent（`agent.py`）

状态机：IDLE → LISTENING → RECORDING → THINKING → PLAYING → 回到 LISTENING。

- **测房间噪声**：开始前先听 0.8 秒，取音量的第 90 百分位作为噪声底。
- **什么时候开始录**：连续两个 50 ms 的块都比噪声底高 12 dB（并且高于 −50 dB）。要求连续两块，是为了不被咔哒声触发。开始时会把之前 0.3 秒也补进去，免得第一个音被切掉。
- **什么时候停**：音量低于“噪声底 + 6 dB”持续 1.5 秒，或者录满 12 秒（一个模型片段的长度）。开始和结束用两个不同的阈值（滞回），避免在边界上来回跳。
- **防止自己听到自己**：播放时麦克风是关着的（半双工），播完还会等 0.4 秒。
- **提示音**：上升的两个音表示“我在听”，下降的两个音表示“收到了”。提示音在麦克风打开之前就放完，不会触发录音。
- **其他模式**：`--push-to-talk`（按回车开始和结束，适合吵的环境），`--file`（不用麦克风，直接读文件），`--echo`（先回放你的录音，再放钢琴）。

## 5. 测试

`tests/` 里有 32 个测试，不需要麦克风或扬声器（其中 7 个用组员的真实权重检查模型接线和两种采样，没有权重时自动跳过）：

- 用一个假模型检查界面传给模型的东西对不对（采样率、长度、强度、种子）；
- 停止按钮能不能真的停下生成；
- 声音检测能不能找到一段录音、会不会忽略咔哒声；
- 旋律追踪在 “Twinkle” 上能不能完全识别对；
- 界面能不能正常搭起来，滑块读数对不对（ᾱ = 0.5 时 t₀ 应该是 496，和 proposal 一致）。

## 6. 组员的模型已经接上（`team_model/`）

```bash
./.venv/bin/python -m nocturne gui --model team_model:load --checkpoint models/v6
```

- `models/v6` 就是训练 notebook 的 `checkpoints/v6` 文件夹，至少要有 `latent_unet.pt` 和 `mel_vae.pt`（不进 git）。
- `team_model/v6_notebook.py`：把 notebook 里的网络（MelVAE、LatentUNet）、噪声调度、采样循环（`reverse_process`）和声码器（`decode_mel`）**原样拷贝**过来。模型代码不是我们写的，notebook 改了就重新拷一遍。权重是严格加载的，代码和权重对不上会直接报错。
- `team_model/adapter.py`：只负责「接线」。录音先统一响度（−20 dBFS），再按数据 notebook 的方法算梅尔谱（和组员存的评估片段对比，误差 0.002 dB）。接着用 VAE 编码成潜变量，在 t₀ 加噪后用组员的采样循环去噪，最后用 VAE 解码回梅尔谱，再转成声音。采样时每一步都会更新进度条和实时预览；按 Stop 会抛出 `Cancelled`，生成随即停下。
- 速度（M 系列 Mac，MPS）：U-Net 每步约 30 ms，强度 0.5 约 20 秒，从零生成约 35 秒。
- **采样开关（Sampler）**：Studio 和 Compare 两个标签页里都有，两个选项：
  - 「Original DDPM」：notebook 原来的采样，一行没改。从零生成会出静音或满屏噪声，notebook 自带的 `ldm_check.png` 也是这样，引导生成则正常。
  - 「clipped x̂₀」：每一步把预测的干净潜变量 x̂₀ 截到真实潜变量的范围内，也就是 DDPM 和 Improved DDPM 参考代码里的 `clip_denoised`，它们截的是图片像素的 [−1, 1]。截断范围取训练潜变量每个通道的 0.05% 和 99.95% 分位数，第一次加载时算好，缓存成 `latent_range.json`。没有发生截断时，结果和原版一样（误差 4×10⁻⁵，有测试检查）。
  - 默认是原版；启动时加 `--sampler x0_clipped` 就默认用修法。每次生成保存的记录里都写了用的是哪个采样器。原因和证据见 `team_model/README.md`。

## 7. 还需要组员给你的东西

1. GMM 基线包装成 `PianoModel`，并设 `supports_guided = False`（权重 `baseline_pca_gmm.joblib` 已经在 zip 里）。
2. 一个装着预计算样本的文件夹（`diffusion_*.wav`、`baseline_*.wav`）。
3. 一个公开的 GitHub 仓库地址，填进 `notebooks/gui_colab.ipynb` 的 `REPO_URL`。
