# Noise to Nocturne

**Generating solo piano audio with mel-spectrogram diffusion**

Course project for 07-380 AI & ML II (Fall 2026), Carnegie Mellon University.
Yuyang Shan, Sunny Zhang, Leo Liu, James Waters.

## Overview

Noise to Nocturne trains a denoising diffusion probabilistic model (DDPM; Ho et al., 2020) to generate
solo piano audio from mel-spectrograms of the MAESTRO v3 dataset. Every output is a newly generated piano
clip of about 12 seconds, produced in one of two ways:

* **Generation from scratch (Function 1).** The model starts from pure Gaussian noise and chooses the
  melody, harmony and texture itself.
* **Guided generation (Function 2).** The model starts from a user's recording instead. A controlled amount
  of noise is added to the recording, and the model generates a new version of it that keeps the
  recording's pitch and rhythm but sounds like a real piano performance.

Guided generation follows SDEdit (Meng et al., 2022), which turns rough image sketches into realistic
images. Its central control is the starting noise level t₀. A small t₀ keeps the output close to the
recording; a large t₀ gives the model more freedom, making the output more realistic but less faithful.
At t₀ = T, guided generation becomes generation from scratch. Measuring this trade-off is the project's
experimental question.

The diffusion model works in the latent space of a mel-spectrogram variational autoencoder (latent
diffusion; Rombach et al., 2022), which makes 12-second clips affordable on Colab GPUs. Users reach both
functions through one audio-in, audio-out application, and a computer that listens to the user and plays
the generated piano back on its speaker serves as the project's embodied agent.

The project combines three techniques from the course:

* **Diffusion models**: the generative model, used for both functions.
* **Principal component analysis**: the feature space for the realism metric and for visualising where
  outputs lie relative to real clips and rough inputs.
* **Gaussian mixture models fitted with EM**: a much simpler generative baseline, to show what the
  diffusion model adds.

## Method

### Audio representation

A raw waveform at 22,050 Hz stores about 262,000 numbers for 12 seconds, and a model working on it has to
get both the single-note scale (tens of samples) and the phrase scale (tens of thousands of samples) right.
A mel-spectrogram instead records which frequencies are loud at each moment. It is a two-dimensional image
with local structure (a note and its harmonics are horizontal lines, an onset is a vertical edge), which
suits a 2D U-Net. Every component of the project (training, both functions, the baseline, the evaluation
and the application) uses the same settings:

| Parameter | Value |
|---|---|
| Channels | mono |
| Sample rate | 22,050 Hz (resampled with soxr) |
| Loudness | −20 dBFS RMS, peaks limited to 0.99 |
| Frame length (n_fft) | 1024 samples (46 ms), Hann window |
| Hop length | 256 samples (11.6 ms), about 86 frames per second |
| Mel bands | 128 (HTK scale, 0 to 11,025 Hz) |
| Amplitude | 20·log₁₀(A / 256) dB, clipped to [−80, 0] dB, scaled linearly to [−1, 1] |
| Clip | 128 × 1024 (about 11.9 s) |

### Mel-spectrogram VAE

A KL-regularised convolutional autoencoder compresses each 128 × 1024 mel-spectrogram into an
8 × 32 × 256 latent (downsampling factor f = 4, c = 8 channels; 13.4 M parameters). It is trained with an
L1 reconstruction loss plus β·KL (β = 10⁻⁴) for 30,000 steps of batch 32 on random 128 × 512 windows. The
setting was chosen from a feasibility comparison of (f, c) = (4, 4), (4, 8) and (8, 8): (4, 4) lost too much
pitch detail, and (4, 8) reconstructed best. The posterior means μ of the training set are scaled to
z₀ = (μ − m) / s, with m the per-channel mean and s the global standard deviation, so that the diffusion
model sees data of roughly unit variance.

### Latent diffusion model

The U-Net (74.1 M parameters) has four resolution levels with 128, 256, 256 and 512 channels, two residual
blocks per level, self-attention at the two lowest resolutions, skip connections and a sinusoidal time
embedding. Training follows DDPM. For each clean latent z₀, a step t is drawn uniformly from {1, …, T}
and the noisy input is formed in closed form,

$$z_t = \sqrt{\bar\alpha_t}\, z_0 + \sqrt{1-\bar\alpha_t}\, \varepsilon, \qquad \varepsilon \sim \mathcal N(0, I),$$

and the network is trained to predict the noise with the simplified loss
$L_\text{simple} = \lVert \varepsilon - \varepsilon_\theta(z_t, t) \rVert^2$. We use T = 1000 with the cosine
schedule (Nichol & Dhariwal, 2021; s = 0.008, β_t clipped at 0.999), which keeps far fewer steps at almost
pure noise than the linear schedule (21 instead of 175 steps with ᾱ_t < 0.001) and spreads the noise levels
more evenly over t, making t₀ a more useful control. Training uses random 256-frame latent windows (about
12 s), Adam at 10⁻⁴ with 500 warm-up steps, batch 32, 50,000 steps, gradient clipping at 1.0 and bfloat16;
an exponential moving average of the weights (decay 0.9999) is used for sampling.

### Function 1: generation from scratch

Sampling starts from z_T ~ N(0, I) with the latent shape 8 × 32 × 256 and applies the DDPM reverse step
from t = T down to t = 1, with the variance fixed to the posterior variance. The final latent is decoded by
the VAE into a mel-spectrogram and then converted to audio. Different noise draws give different clips,
and a fixed seed makes a clip reproducible.

### Function 2: guided generation

Guided generation reuses the trained model without retraining:

1. Convert the recording to a mel-spectrogram with exactly the settings above, and encode it with the VAE
   into a scaled latent y₀.
2. Choose a starting step t₀ and add noise in closed form:
   $z_{t_0} = \sqrt{\bar\alpha_{t_0}}\, y_0 + \sqrt{1-\bar\alpha_{t_0}}\, \varepsilon$.
3. Run the same reverse steps as in Function 1, from t₀ down to 1.

At a moderate t₀, the coarse structure of the input (which notes are played, and when) survives the noise,
while the fine detail (timbre, room sound, recording noise) is drowned out and filled in again the way the
model learned from real piano recordings. Real-world noise such as hum or reverberation is not Gaussian, so
instead of estimating a matching time step, enough Gaussian noise is added to cover it, and the model
removes both. The input does not have to be piano: phone recordings of piano improvisations, melodies
rendered with a simple synthesizer, and non-piano sounds such as humming or whistling all keep some
influence at moderate t₀. For hummed melodies, a second route first tracks the pitch with pYIN (Mauch &
Dixon, 2014) and renders it as clean tones before guided generation.

### Converting back to audio

Phase and some detail are discarded in a mel-spectrogram, so it cannot be inverted exactly. The project
decoder reconstructs the waveform with the Griffin–Lim algorithm (Griffin & Lim, 1984; 32 iterations),
followed by 48 refinement iterations that rescale the magnitudes to match the target mel bands. The
round trip of real clips through this decoder sets the quality ceiling of the whole system.

### Baseline

Each 128 × 1024 training mel-spectrogram is flattened into a vector of 131,072 values, PCA keeps the top
k = 32 directions (63.8 % of the variance), and a GMM with K = 16 full-covariance components is fitted to
the projections with EM. To generate, a component is chosen by its weight, a vector is drawn from it and
mapped back through the PCA basis. Every direction PCA discards is filled with its average, so the
baseline's samples are expected to sound like blurred, averaged piano texture without clear notes.

### Evaluation

* **Realism.** A separate PCA with k′ = 128 components is fitted on validation clips. Real test clips and
  generated clips are projected into it, a Gaussian is fitted to each set, and the Fréchet distance between
  the two Gaussians is reported (lower is better), the idea behind FID (Heusel et al., 2017) with PCA
  features in place of Inception features. k′ is larger than the baseline's k, so that the metric does not
  favour the baseline within its own directions.
* **Faithfulness** (guided generation only). Frame-by-frame cosine similarity between the 12-dimensional
  chroma vectors (energy per pitch class) of input and output, which rewards keeping the input's notes
  regardless of timbre.
* **Qualitative.** Mel-spectrogram images, listening examples, and a 2D PCA scatter plot of real clips,
  rough inputs and outputs.

### Experimental question

*What is the effect on the faithfulness and realism of guided-generation outputs when we change the
starting noise level t₀?*

A fixed set of rough inputs is run through guided generation at six noise levels, defined by the share of
the input's signal power that the noising step keeps, with 10 seeds per input:

| ᾱ_t₀ | 0.9 | 0.7 | 0.5 | 0.3 | 0.1 | 0.01 |
|---|---|---|---|---|---|---|
| t₀ (cosine schedule) | 199 | 364 | 496 | 628 | 794 | 936 |

Faithfulness is expected to fall and realism to rise as t₀ grows; the goal is to find the range where both
are acceptable. The sweep is repeated for the three kinds of input (piano recordings, synthesized
renderings, non-piano sounds).

## Data

* **MAESTRO v3.0.0** (Hawthorne et al., 2019): about 200 hours of virtuoso piano performances recorded on
  Yamaha Disklavier pianos at the International Piano-e-Competition, released under CC BY-NC-SA 4.0. We use
  a subset of 12 hours for training, 2 hours for validation and 2 hours for testing, split by performance
  so that no performance appears in both training and evaluation. Training windows are drawn at random
  offsets from the non-silent parts of each performance; evaluation uses fixed crops.
* **Our own recordings**: phone recordings of piano improvisations by group members, used as inputs for
  guided generation and in the demo.

## Current status

| Component | Status |
|---|---|
| Mel pipeline | Round-trip ceiling on 48 held-out crops: pitch distance 0.065 |
| Mel-VAE (f = 4, c = 8) | Trained. Mel error 0.34 dB, pitch distance 0.081 (ceiling 0.065, target ≤ 0.080), noise-floor rise +0.8 dB below 2 kHz and +6.2 dB at 2–8 kHz |
| Latent U-Net | Trained for 50,000 steps; loss falls from 0.34 to 0.21 |
| GMM baseline | Fréchet distance 517 to the test set (real training clips: 210) |
| Guided generation | Working at all six noise levels |
| Generation from scratch | With the reference DDPM sampler, samples collapse to near-silence or saturated noise (Fréchet distance 58,310). A variant that clips the predicted clean latent at every step (the `clip_denoised` step of the DDPM reference code) gives piano-like samples in first tests; its Fréchet distance is being measured |
| t₀ experiment | In progress |

## The application

The application is a Gradio web interface with two views, plus a hands-free agent for the terminal.

**Device view.** The view that opens first, designed for full screen. The window becomes the front panel
of a single machine: press the large button in the round speaker grille (or Space) and play, sing, hum or
whistle. Recording stops when the performer stops, the model generates a piano version, and the browser
plays the result on the computer's default audio output. An LED ring around the button shows the input
level, the generation progress and the playback position, and a light next to the microphone is on
whenever it listens. The screen shows the live level, the model's sketch while it generates, and the
spectrogram of the piece. A fader sets how much the model may change the take (the strength 1 − ᾱ_t₀; its
own small display shows t₀), PLAY plays or pauses the piece on the screen, REGENERATE makes the same
recording again with the fader's current setting and a new seed, and SOMETHING NEW generates from scratch.
REGENERATE appears whenever the piece on the screen was made from a recording; its light blinks when the
fader is set differently from that piece. The last ten pieces, with their recordings, are kept across
restarts: turning the RECENT knob (drag, scroll or arrow keys) slides through them on the screen, and
pushing it plays the one shown. The PLAY / PAUSE knob follows the piece as it plays, with a ring of lights
for the position: push it to play or pause, turn it to move through the piece. Slide switches choose the
sampler and hands-free mode (the machine keeps listening for the next take).

With the Clipped sampler, a third of the pieces generated from scratch come out nearly silent: an empty
spectrogram or a few scattered notes (21 of 64 test runs; less than 8% of the spectrogram above −60 dB). The
model's preview shows this early: how full the preview is at 17% of the run predicts how full the result
will be (correlation 0.998). The device therefore checks the first preview after 15% of the run and, when
it is that empty, says so and starts again with a new seed, at most twice. On the 64 test runs the check
caught all 21 nearly silent pieces and stopped none of the others; it adds about 7% to the average wait,
and about 3.5% of pieces stay nearly silent after two retries. The Studio never retries, so experiments
see every result.

**Studio view.** The view for experiments, opened by adding `?studio` to the address
(for example `http://127.0.0.1:7860/?studio`):

* record or upload any sound, or leave the input empty to generate from scratch;
* the strength slider with its t₀, a seed field for reproducible results, and the choice of sampler;
* an optional melody route for humming and whistling (pitch tracking first);
* input and output side by side, each with its mel-spectrogram, and a live preview of the spectrogram
  emerging from the noise while the model runs, with a Stop button;
* the faithfulness score (chroma similarity) of each result;
* when a baseline model or a folder of precomputed samples is loaded (`--baseline`, `--samples`), a Compare
  tab that plays diffusion and baseline samples made with the same seed, and a Samples tab.

Every result is saved with its input and parameters under `sessions/`, so recordings made with the
application can serve directly as experiment inputs.

**Embodied agent** (`python -m nocturne agent`). A hands-free loop of listening, recording, generating and
playing. It calibrates to the room's noise floor, starts recording when the sound rises well above it
(ignoring short clicks), stops after a pause, generates, and plays the piano on the speaker. The microphone
is closed while the speaker plays, so the agent never records itself, and short chimes signal when it is
listening and when it has received a take. Push-to-talk and file-input modes cover noisy rooms and demos
without a microphone.

**Model interface.** The application talks to generative models through one interface, `PianoModel`
(`nocturne/model_api.py`): `generate(recording, strength, seed, progress)` returns audio, a mel-spectrogram
and metadata, and the progress callback drives the live preview and the Stop button. The latent diffusion
model is connected through `team_model/`, which uses the network definitions, noise schedule, reverse
process and decoder of the training notebook without modification and loads the checkpoints strictly, so
any mismatch between code and weights is reported at start-up. Two samplers are offered: **Original**, the
training notebook's DDPM sampler, and **Clipped**, the same update with the predicted clean latent clamped
to the range of real latents (see [team_model/README.md](team_model/README.md)). Without a model, the
application runs a clearly labelled placeholder synthesizer, so that the interface can be tested without
the weights.

## Installation

### Requirements

| | macOS | Windows |
|---|---|---|
| System | Mac with Apple silicon (M1 or later), macOS 14 Sonoma or later | Windows 10 or 11, 64-bit |
| Python | 3.12 or newer | 3.12 or newer, 64-bit |
| GPU | the Apple GPU is used automatically | optional NVIDIA GPU (CUDA); otherwise the CPU is used |
| Disk space | about 2 GB (1.4 GB for the Python environment, 0.4 GB for the model weights) | same |

Intel-based Macs are not supported, because current PyTorch releases are no longer built for them. The
installation was tested on macOS 26 (Apple M5) with Python 3.12 and 3.14.

Expected time per clip, including the conversion to audio:

| Hardware | Strength 0.5 (496 steps) | From scratch (1000 steps) |
|---|---|---|
| Apple M5, GPU | about 20 s | about 35 s |
| Apple M5, CPU only | about 2 min | about 4 min |

Without a GPU, expect several minutes per clip; an NVIDIA GPU is faster than the CPU by a wide margin.

### macOS

All commands run in the Terminal app.

1. **Install Git.** If `git --version` does not print a version, install Apple's command line tools:

   ```bash
   xcode-select --install
   ```

2. **Install Python 3.12 or newer** with the macOS installer from [python.org](https://www.python.org/downloads/macos/),
   or with Homebrew (`brew install python@3.12`). Check the version:

   ```bash
   python3 --version
   ```

   If this prints 3.9 (the version that comes with macOS), use the full name of the version you installed
   in step 4 instead of `python3`, for example `python3.12`.

3. **Download the code.**

   ```bash
   git clone https://github.com/leoliu012/noise-to-nocturne.git
   cd noise-to-nocturne
   ```

4. **Create a virtual environment and install the dependencies.** This downloads about 1.4 GB and takes a
   few minutes.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. **Add the model weights.** Download `latent_unet.pt`, `mel_vae.pt` and `latent_range.json` from the
   [Releases page](https://github.com/leoliu012/noise-to-nocturne/releases) and move them into `models/v6`:

   ```bash
   mkdir -p models/v6
   mv ~/Downloads/latent_unet.pt ~/Downloads/mel_vae.pt ~/Downloads/latent_range.json models/v6/
   ```

   With the GitHub CLI installed and signed in, `gh release download v6-weights --dir models/v6` does the same.

6. **Check the installation.** All tests should pass (one optional test is skipped); with the weights in
   place this takes about a minute.

   ```bash
   python -m pytest -q
   ```

7. **Start the application.** It opens in the browser at http://127.0.0.1:7860; stop it with Ctrl+C.

   ```bash
   python -m nocturne gui --model team_model:load --checkpoint models/v6
   ```

   To start it again later, open a new Terminal window and run:

   ```bash
   cd noise-to-nocturne
   source .venv/bin/activate
   python -m nocturne gui --model team_model:load --checkpoint models/v6
   ```

8. **Optional.** Recordings in M4A format (for example iPhone voice memos) need ffmpeg:
   `brew install ffmpeg`. WAV, FLAC, OGG and MP3 work without it.

**Microphone access.** In the browser views, the browser asks for permission the first time. The terminal
agent (`python -m nocturne agent`) needs permission for the Terminal app, which macOS asks for on first use;
it can be changed later in System Settings → Privacy & Security → Microphone.

### Windows

All commands run in PowerShell (Start menu → "PowerShell").

1. **Install Git** from [git-scm.com](https://git-scm.com/download/win), or:

   ```powershell
   winget install --id Git.Git -e
   ```

2. **Install Python 3.12 or newer (64-bit)** from [python.org](https://www.python.org/downloads/windows/).
   In the installer, tick **Add python.exe to PATH**. Alternatively:

   ```powershell
   winget install --id Python.Python.3.12 -e
   ```

   Close and reopen PowerShell, then check the version:

   ```powershell
   py -3.12 --version
   ```

   If you installed a different version, use it in step 4 (for example `py -3.14`).

3. **Download the code.**

   ```powershell
   git clone https://github.com/leoliu012/noise-to-nocturne.git
   cd noise-to-nocturne
   ```

4. **Create and activate a virtual environment.**

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   ```

   If PowerShell reports that running scripts is disabled, allow it once for your user account and activate
   again:

   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   .venv\Scripts\Activate.ps1
   ```

   In the classic Command Prompt, activate with `.venv\Scripts\activate.bat` instead.

5. **Computers with an NVIDIA GPU only: install PyTorch with CUDA first.** The default PyTorch package for
   Windows runs on the CPU only. Open [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/),
   choose Stable, Windows, Pip, Python and a CUDA version, and run the `pip3 install torch ...` command it
   shows (torch alone is enough). Skip this step on computers without an NVIDIA GPU.

6. **Install the dependencies.** This downloads about 1.4 GB (more with CUDA) and takes a few minutes. An
   already installed CUDA build of PyTorch is kept.

   ```powershell
   pip install -r requirements.txt
   ```

7. **Add the model weights.** Download the three files attached to the
   [Releases page](https://github.com/leoliu012/noise-to-nocturne/releases) directly into `models\v6` with
   the GitHub CLI, and check them:

   ```powershell
   gh release download v6-weights --dir models\v6
   Get-ChildItem models\v6
   ```

   The folder should contain `latent_unet.pt` (about 296 MB), `mel_vae.pt` (about 53 MB) and
   `latent_range.json` (about 1 KB). `gh` creates the folder if it does not exist.

   If PowerShell reports that `gh` is not recognised, install the GitHub CLI first:

   ```powershell
   winget install --id GitHub.cli -e
   ```

   Then close and reopen PowerShell so that the `gh` command is found, return to the project, activate the
   environment again and sign in to GitHub (choose GitHub.com and follow the prompts in the browser):

   ```powershell
   cd noise-to-nocturne
   .venv\Scripts\Activate.ps1
   gh auth login
   ```

   After that, run the two commands above.

8. **Check the installation.** All tests should pass (one optional test is skipped). With an NVIDIA GPU, the
   second command should print `True`.

   ```powershell
   python -m pytest -q
   python -c "import torch; print(torch.cuda.is_available())"
   ```

9. **Start the application.** It opens in the browser at http://127.0.0.1:7860; stop it with Ctrl+C.

   ```powershell
   python -m nocturne gui --model team_model:load --checkpoint models\v6
   ```

   To start it again later, open a new PowerShell window and run:

   ```powershell
   cd noise-to-nocturne
   .venv\Scripts\Activate.ps1
   python -m nocturne gui --model team_model:load --checkpoint models\v6
   ```

10. **Optional.** Recordings in M4A format need ffmpeg: `winget install --id Gyan.FFmpeg -e`, then open a
    new PowerShell window. WAV, FLAC, OGG and MP3 work without it.

**Microphone access.** In the browser views, the browser asks for permission the first time. For the
terminal agent, allow desktop apps to use the microphone in Settings → Privacy & security → Microphone.

### Troubleshooting

| Problem | Solution |
|---|---|
| `python3: command not found`, or `py` is not recognised | Python is not installed or not on the PATH. Install it as in step 2, then open a new terminal window |
| `No matching distribution found for torch` | Use 64-bit Python 3.12 or newer, on Windows or on a Mac with Apple silicon |
| `FileNotFoundError: ... latent_unet.pt not found` | The weights are not in `models/v6`; repeat the weights step |
| The page does not open, or port 7860 is in use | Open http://127.0.0.1:7860 by hand, or start with `--port 7861` |
| The microphone does not work in the browser | Open the page at http://127.0.0.1 rather than a network address, or use `--share` (browsers allow recording only on HTTPS pages and on the local computer) |
| Generation from scratch gives silence or noise | Select the **Clipped** sampler, or start with `--sampler x0_clipped` (see Current status) |
| Generation is very slow | The model is running on the CPU. On Windows with an NVIDIA GPU, install the CUDA build of PyTorch (step 5) |

## Usage

Start the application with the trained model (it opens at http://127.0.0.1:7860):

```bash
python -m nocturne gui --model team_model:load --checkpoint models/v6
```

| Option | Effect |
|---|---|
| `--sampler x0_clipped` | start with the Clipped sampler selected (default: `notebook`, the Original sampler) |
| `--device cuda\|mps\|cpu` | choose the device instead of detecting it |
| `--share` | create a temporary public HTTPS link, so others can use the application in their browser |
| `--host 0.0.0.0` | serve on the local network (browsers allow microphone recording only over HTTPS or on localhost) |
| `--sessions-dir DIR` | where results are saved (`''` turns saving off) |

Run the embodied agent, or list the audio devices:

```bash
python -m nocturne agent --model team_model:load --checkpoint models/v6 --strength 0.5
python -m nocturne agent --model team_model:load --checkpoint models/v6 --file examples/twinkle_rough.wav --once
python -m nocturne devices
```

Useful agent options: `--push-to-talk` (Enter starts and stops a take), `--route melody` (for humming),
`--seed N`, `--echo` (play the take back before the answer), `--input-device` and `--output-device`,
`--no-cues`, `--scratch` (generate from scratch without listening). `python -m nocturne agent --help` lists
all options. Without `--model`, both commands run the placeholder synthesizer.

[notebooks/gui_colab.ipynb](notebooks/gui_colab.ipynb) holds the cells that start the application inside a
Colab notebook with a public link. The agent needs a real microphone and speaker, so it runs on a laptop.

## Repository structure

```
nocturne/              the application
  model_api.py         PianoModel interface and model loading
  engine.py            shared generation pipeline for the GUI and the agent
  app.py               Gradio application and the Studio view
  device.py            Device view
  theme.py             visual theme
  agent.py             voice activity detection and the listen–generate–play loop
  audio.py             audio loading, loudness, display spectrograms, chroma similarity
  melody.py            pYIN note tracking and tone synthesis for the melody route
  samples.py, viz.py   precomputed samples and spectrogram figures
  standin.py           placeholder synthesizer used when no model is loaded
  cli.py               command-line entry point (python -m nocturne)
team_model/            the latent diffusion model
  v6_notebook.py       networks, noise schedule, reverse process and decoder from the training notebook
  adapter.py           audio → mel → latent → sampling → audio, as a PianoModel
docs/                  INTEGRATION.md (connecting a model), model_template.py
examples/              example inputs
notebooks/             Colab cells for the application
tests/                 test suite (no audio hardware needed)
```

## Tests

```bash
python -m pytest -q
```

The tests that need the model weights are skipped when `models/v6/` is empty.

## References

* Griffin, D., & Lim, J. (1984). Signal estimation from modified short-time Fourier transform. *IEEE
  Transactions on Acoustics, Speech, and Signal Processing*, 32(2), 236–243.
* Hawthorne, C., et al. (2019). Enabling factorized piano music modeling and generation with the MAESTRO
  dataset. *ICLR*.
* Heusel, M., et al. (2017). GANs trained by a two time-scale update rule converge to a local Nash
  equilibrium. *NeurIPS*.
* Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. *NeurIPS*.
* Mauch, M., & Dixon, S. (2014). pYIN: A fundamental frequency estimator using probabilistic threshold
  distributions. *ICASSP*.
* McFee, B., et al. (2015). librosa: Audio and music signal analysis in Python. *Proceedings of the 14th
  Python in Science Conference*.
* Meng, C., et al. (2022). SDEdit: Guided image synthesis and editing with stochastic differential
  equations. *ICLR*.
* Nichol, A. Q., & Dhariwal, P. (2021). Improved denoising diffusion probabilistic models. *ICML*.
* Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). High-resolution image synthesis
  with latent diffusion models. *CVPR*.

## Data licence

MAESTRO v3.0.0 is released under CC BY-NC-SA 4.0. This project uses it for non-commercial coursework.
