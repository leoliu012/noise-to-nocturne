# team_model: the v6 latent diffusion model in the app

```bash
python -m nocturne gui --model team_model:load --checkpoint models/v6                         # switch starts on the notebook's sampler
python -m nocturne gui --model team_model:load --checkpoint models/v6 --sampler x0_clipped    # switch starts on the fix
```

The GUI has a **Sampler** switch (Studio and Compare tabs):

* `notebook`: "Original DDPM (the notebook's sampler)", `reverse_process` from the notebook, unchanged.
* `x0_clipped`: "DDPM with clipped x̂₀ (clip_denoised fix)", see below. Needed for generation from scratch.

The agent uses `--sampler` too. Every saved result records which sampler made it.

`models/v6` is the training notebook's `checkpoints/v6` folder. Only `latent_unet.pt` and `mel_vae.pt`
are needed (`mel_vae.pt` also holds the latent scaling m, s and the data manifest's mel settings);
`eval_crops.npz` is used by an optional test. The weights are not in git. The clipped sampler also needs
the range of real latents. It is measured once and cached as `latent_range.json` next to the weights,
from `latents_train.pt` (the training latents) if present, otherwise from `eval_crops.npz`.

## What comes from where

* `v6_notebook.py`: cells 10, 28 and 31 of `Train_LatentDiffusion_Colab.ipynb`, copied unchanged
  (`MelVAE`, `LatentUNet`, the cosine schedule, `q_sample`, `reverse_process`, `decode_mel`). Only its
  header is new: imports, the manifest constants and `use(config, device)`. If the notebook changes,
  copy the cells again. Loading is strict, so a mismatch between the code and the weights fails at once.
* `adapter.py` (the app side):
  * levels the take to −20 dBFS RMS with peaks at most 0.99 (the manifest's `rms_dbfs` and `peak_limit`);
  * computes the mel exactly as the data notebook did. On the 48 stored evaluation crops it matches to
    0.002 dB on average, which is float16 rounding;
  * pads the mel to 1024 frames with silence, as the notebook's latent cache does, and encodes the
    posterior mean, z0 = (μ − m) / s;
  * picks t0 from the slider with the notebook's `T0_GRID` rule, then runs `q_sample` and the
    notebook's `reverse_process` (or the clipped variant, see below) from t0;
  * decodes z·s + m with the Mel-VAE, cuts the result to the take's length and runs `decode_mel`.

  While the U-Net runs, the adapter reports each step to the GUI and raises `Cancelled` when Stop is
  pressed. About every 1/25 of the run it draws a preview from the current x0 estimate; this is only
  a picture and does not change sampling. From scratch (no take, or strength 1) starts from pure
  noise at t = 1000, as Function 1 does. Torch weights are loaded with `weights_only=True`.

## Why generation from scratch needs the clipped sampler (a sampler issue, not training)

With the notebook's own sampler, generation from scratch gives near-silence or saturated noise, on
Colab (`samples/ldm_check.png`, Fréchet 58,310 vs 517 for the GMM in `ldm_metrics.json`) and here
in float32 on MPS alike. Guided generation (t0 ≤ 936) looks right. Training looks healthy: the loss
falls smoothly from 0.34 to 0.21 over 50,000 steps.

Where it goes wrong (seed 1, first steps from t = 1000):

| t | β_t | 1/√(1−β_t) | std(ε̂ − z) | std of the posterior mean |
|---|---|---|---|---|
| 1000 | 0.999 | 31.6 | 0.018 | 0.59 (should be about 0.002) |
| 999 | 0.75 | 2.0 | 0.24 | 0.98 |

At the top of the schedule ᾱ ≈ 2·10⁻⁹. With ε-prediction, the model's small error there is
multiplied by 1/√(1−β_t), so wrong structure enters at the very first steps and grows. Starting at
t = 999 instead of 1000 is not enough.

The fix (`x0_clipped`, `reverse_process_clipped` in `adapter.py`) needs no retraining. The same posterior is computed in its x0 form:
x̂0 = (z − √(1−ᾱ_t)·ε̂)/√ᾱ_t is clamped per channel to the range of real scaled latents,
then μ = √ᾱ_{t−1}·β_t/(1−ᾱ_t)·x̂0 + √α_t·(1−ᾱ_{t−1})/(1−ᾱ_t)·z_t. This is the `clip_denoised` step of
the DDPM and Improved DDPM reference code. They clamp image pixels to [−1, 1]; here the bounds are the
0.05% and 99.95% quantiles of each latent channel over 2.8 million positions of the training latents
(about −3 to −5 below and +3 to +4 above). As in the Improved DDPM code, the coefficients are computed in
float64. Without the clamp it matches the notebook's update to 4·10⁻⁵ (a test checks this).

From scratch, five seeds with the clamp, none of which came out saturated:

* seeds 1 and 2: dense piano-like spectrograms with clear onsets and harmonics (24% of bins at the
  floor, against 41% in real crops);
* seeds 11 and 12: sparser phrases in the lower register (52% and 65% at the floor);
* seed 7380: a mostly quiet clip with a few notes.

Guided generation barely changes, because the clamp rarely binds there. On evaluation crop 0 the two
samplers differ by 0.008 dB (strength 0.5) and 0.009 dB (strength 0.9) on average, and their chroma
similarity to the input is the same (0.915 and 0.735).

Both samplers are offered so the team can compare them; the notebook's stays the default. Other
options are v-prediction or a schedule that stops short of ᾱ ≈ 0, but both need retraining.

Side note: cell 4 of the notebook copy we received has `IN_COLAB = True` on its own indented line after
the imports, which Python rejects (IndentationError). It belongs inside the `try` block after `drive.mount`.
