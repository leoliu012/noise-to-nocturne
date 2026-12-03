# team_model: the latent diffusion model

This package connects the project's latent diffusion model (a mel-spectrogram VAE and a latent U-Net,
version 6 of the design) to the application as a `PianoModel`.

```bash
python -m nocturne gui --model team_model:load --checkpoint models/v6                         # Original sampler selected
python -m nocturne gui --model team_model:load --checkpoint models/v6 --sampler x0_clipped    # Clipped sampler selected
```

## Samplers

The GUI offers a **Sampler** switch (bottom right of the Device view, under More settings in the Studio
view, and in the Compare tab):

* `notebook`, shown as **Original**: the training notebook's DDPM reverse process, unchanged.
* `x0_clipped`, shown as **Clipped**: the same update with the predicted clean latent clamped at every step
  (see below). Required for generation from scratch.

`--sampler` sets the initial position of the switches; the agent has no switch and uses it directly. Every
saved result records the sampler that produced it.

## Files

`models/v6` holds the training notebook's checkpoint folder (`checkpoints/v6`). The weights are not stored
in git.

| File | Purpose |
|---|---|
| `latent_unet.pt` | U-Net weights (exponential moving average) |
| `mel_vae.pt` | Mel-VAE weights, the latent scaling m and s, and the mel settings of the data pipeline |
| `latent_range.json` | per-channel range of real latents, used by the Clipped sampler |
| `eval_crops.npz` | optional: held-out evaluation crops, used by a test of the mel pipeline |

`latent_range.json` is computed once and cached next to the weights, from `latents_train.pt` (the training
latents) when present, otherwise from `eval_crops.npz`. Without either, only the Original sampler is offered.

## Implementation

* `v6_notebook.py` contains cells 10, 28 and 31 of the training notebook (`Train_LatentDiffusion_Colab.ipynb`)
  without modification: `MelVAE`, `LatentUNet`, the cosine schedule, `q_sample`, `reverse_process` and
  `decode_mel`. Only its header is added (imports, the data-manifest constants and `use(config, device)`).
  When the training notebook changes, the cells are copied again. Checkpoints are loaded strictly, so any
  mismatch between code and weights is reported at start-up, and torch files are read with
  `weights_only=True`.
* `adapter.py` implements the pipeline around them:
  1. level the recording to −20 dBFS RMS with peaks of at most 0.99, as in the data pipeline;
  2. compute the mel-spectrogram with the data pipeline's settings (on the 48 stored evaluation crops it
     matches the stored mel-spectrograms to 0.002 dB on average, the rounding error of float16 storage);
  3. pad to 1024 frames with silence, as the training latent cache does, and encode the posterior mean as
     z₀ = (μ − m) / s;
  4. map the strength slider to t₀ with the notebook's rule, apply `q_sample`, and run the reverse process
     from t₀ (generation from scratch starts from pure noise at t = 1000);
  5. decode z·s + m with the Mel-VAE, trim to the recording's length, and convert to audio with
     `decode_mel`.

  During sampling the adapter reports every step to the GUI, which can interrupt it (Stop). About 25 times
  per run it decodes the current estimate of x₀ as a preview picture; the preview does not affect sampling.

## Generation from scratch and the Clipped sampler

With the training notebook's sampler, generation from scratch produces near-silence or saturated noise.
This happens on Colab (`samples/ldm_check.png`; Fréchet distance 58,310 against 517 for the GMM baseline in
`ldm_metrics.json`) and identically in float32 on Apple MPS. Guided generation (t₀ ≤ 936) is unaffected, and
training is healthy: the loss falls smoothly from 0.34 to 0.21 over 50,000 steps.

The first reverse steps from t = 1000 (seed 1) show where the samples go wrong:

| t | β_t | 1/√(1−β_t) | std(ε̂ − z) | std of the posterior mean |
|---|---|---|---|---|
| 1000 | 0.999 | 31.6 | 0.018 | 0.59 (expected: about 0.002) |
| 999 | 0.75 | 2.0 | 0.24 | 0.98 |

At the top of the cosine schedule ᾱ ≈ 2·10⁻⁹. With ε-prediction, the network's small error there is
multiplied by 1/√(1−β_t), so incorrect structure enters in the first steps and grows. Starting at t = 999
instead of 1000 does not prevent it.

The Clipped sampler (`reverse_process_clipped` in `adapter.py`) addresses this without retraining. It
computes the same posterior in its x₀ form: x̂₀ = (z − √(1−ᾱ_t)·ε̂)/√ᾱ_t is clamped per channel to the
range of real scaled latents, and then μ = √ᾱ_{t−1}·β_t/(1−ᾱ_t)·x̂₀ + √α_t·(1−ᾱ_{t−1})/(1−ᾱ_t)·z_t. This is
the `clip_denoised` step of the DDPM and Improved DDPM reference implementations, which clamp image pixels to
[−1, 1]. Latents have no fixed range, so the bounds are the 0.05 % and 99.95 % quantiles of each channel over
2.8 million positions of the training latents (about −3 to −5 below and +3 to +4 above). As in the Improved
DDPM code, the coefficients are computed in float64. Without the clamp, the update matches the notebook's to
within 4·10⁻⁵, which a test verifies.

Five seeds from scratch with the Clipped sampler, none of them saturated:

* seeds 1 and 2: dense, piano-like spectrograms with clear onsets and harmonics (24 % of bins at the floor,
  against 41 % in real crops);
* seeds 11 and 12: sparser phrases in the lower register (52 % and 65 % at the floor);
* seed 7380: a mostly quiet clip with a few notes.

Guided generation barely changes, because the clamp rarely takes effect there. On evaluation crop 0 the two
samplers differ by 0.008 dB (strength 0.5) and 0.009 dB (strength 0.9) on average, and their chroma
similarity to the input is identical (0.915 and 0.735).

The Original sampler remains the default until the Clipped sampler has been evaluated with the Fréchet
distance. Alternatives that address the cause directly, v-prediction or a schedule that stops short of
ᾱ ≈ 0, would require retraining.
