# Architecture and Training (owner: Youssef)

## 1. Task and model format
The model receives one window of the corrupted IMU signal, 1024 samples (1.07 s at 960 Hz) by 6 channels
(ax, ay, az in m/s², gx, gy, gz in rad/s), normalized per channel with the train-split statistics
(`norm_stats.npz`). It returns two things, following the team format:

* `x_hat` [B, 1024, 6]: the cleaned signal (normalized units, converted back to physical units for evaluation),
* `logits` [B, 1024, 2]: a Normal/Fault score for every sample.

## 2. Architecture (3.84 M parameters)
The model has three parts: an encoder that reads the shaken signal, a decoder that writes the clean signal,
and a Fault head.

**Encoder.**
1. *Convolutional stem.* Three 1-D convolutions (kernel 7, 5, 5; channels 64, 128, 256; GroupNorm + GELU). The last two
   have stride 2, so the sequence goes 1024 → 512 → 256 time steps. Vibration at 50–200 Hz has a period of
   5–19 samples, so short convolutions are a good fit for detecting local oscillations. Shortening the sequence 4× makes
   self-attention 16× cheaper and lets the model fit the team budget of under 40 minutes on a T4.
2. *Positional embedding.* A learned vector per time step (256 × 256) is added, because attention by itself has no
   notion of order.
3. *Transformer encoder.* 4 pre-norm layers, 8 heads, width 256, feed-forward 1024, dropout 0.1, GELU.
   Each of the 256 tokens covers about 4.2 ms, and attention lets every token use the whole 1.07 s window. This is what
   separates vibration from motion when they share the same band (the `overlap` case). A local filter cannot tell
   them apart there, but the window-level context (a periodic pattern that is consistent across the 6 axes with fixed
   gains and delays) can.

**Denoising decoder.** Two transposed convolutions (256 → 512 → 1024 steps), each followed by a convolution that also
receives the stem features at the same resolution (U-Net skip connections). The skips bring back the fine time detail
lost by downsampling. A final 1 × 1 convolution predicts the **vibration** `v_hat`, and the output is
`x_hat = x − v_hat` (residual learning). Predicting what to remove is easier than rebuilding the whole flight signal,
and the model starts out close to "do nothing" rather than at random output.

**Fault head.** A convolution (kernel 9) + 1 × 1 convolution on the full-resolution decoder features gives per-sample
Normal/Fault logits. It shares the encoder with the denoiser: the features that locate the vibration also tell
whether it carries a fault signature.

## 3. Loss (shared by all trained models)
`L = 1.0 · MSE_time + 0.5 · L1(log(1+|STFT(x_hat)|), log(1+|STFT(x)|)) + 0.2 · CE_weighted(logits, y)`

* **Time MSE** on normalized signals: the main denoising objective.
* **Frequency term**: STFT with a 128-sample Hann window (7.5 Hz bins) and hop 32, compared in log magnitude. It
  penalizes leftover vibration peaks that are small in the time domain but obvious in the spectrum, and it keeps the
  low-frequency motion content in place.
* **Fault term**: cross-entropy weighted by inverse class frequency on the training labels (Normal 0.76, Fault 1.48).
  Fault is about one third of the training samples.

The ablation configurations set the frequency weight to 0 (`transformer_nofreq.yaml`) or remove the Fault head
(`transformer_nofault.yaml`). Everything else is the same.

## 4. Training procedure
| Setting | Value |
|---|---|
| Data | 2553 train windows, 607 validation windows (60-second block split with 1024-sample edge gaps) |
| Optimizer | AdamW, lr 1e-3, weight decay 0.01, batch 32, gradient clipping at 1.0 |
| Schedule | 2 epochs linear warm-up, then cosine decay to 0 over 120 epochs |
| Curriculum | epochs 1–5 use only "easy" windows (target SNR ≥ 5 dB, 1250 windows); all windows after that |
| Precision | mixed precision (fp16 autocast + gradient scaling) |
| Model selection | the epoch with the lowest **validation denoising loss** (time + frequency terms) |
| Early stopping | 15 epochs without improvement of that loss; 40 min budget per run |
| Seeds | 0, 1, 2 (weights init, data order); about 16–19 min per run on an RTX 3060 Ti |
| Checkpoints | `checkpoints/transformer_seed{S}.pt` (weights, model config, training config, normalization statistics); a `_last.pt` file every epoch for `--resume` |

**Two decisions made from the first runs (worth explaining in the defense).**
1. *Learning rate.* With lr 3e-4 and only ~80 steps per epoch, the model had not moved away from the identity after
   3 epochs (validation error equal to doing nothing). With lr 1e-3 and warm-up, its validation error after 3 epochs
   was already half of the CNN baseline's at the same epoch.
2. *Selecting on the denoising loss, not the total loss.* In the first full runs, the Fault cross-entropy on
   validation started to rise after about epoch 25. Training cross-entropy dropped to almost 0, so the Fault head
   memorizes the 2553 training windows. That rise pushed the total validation loss up, so early stopping cut the runs
   at epochs 41–51 while the denoising error was still falling. After switching the selection criterion to the
   denoising part, every seed trained the full 120 epochs. The validation time error fell from about 0.04 to 0.019
   (normalized MSE), and the SNR gain on `test_main` rose from 12.7 to 15.2 dB. The Fault head is still trained with
   the same weight. Its F1 at the selected epoch is similar to or better than in the first run, but its probabilities
   are over-confident (high cross-entropy). See the limitations.

![Training curves](../figures/curves_transformer.png)

*Figure: training (dashed) and validation (solid) losses for the 3 seeds. Validation time and frequency errors
decrease until the learning rate reaches 0 (epochs 100–120). The validation Fault cross-entropy rises after about
epoch 30 (over-confidence on a small training set).*

## 5. Results on the corrected protocol (version 2)

All models were retrained on version 2 data (±5% jitter, disjoint train/test frequency bands) on 22 Dec 2026, with the
same configs and 120 epochs (Transformer: 3 seeds). SNR gain in dB:

| Test set | Notch + low-pass | CNN AE | BiGRU | Transformer | no freq. loss | no fault head |
|---|---|---|---|---|---|---|
| test_main / all cases | 6.4 | 12.0 | 16.1 | 15.3 ± 0.0 | 13.6 | 16.3 |
| test_main / time_varying | 12.9 | 16.9 | 19.7 | **22.6 ± 0.1** | 19.4 | 23.4 |
| test_main / overlap | 2.9 | 8.3 | 13.0 | 12.3 ± 0.1 | 10.8 | 13.0 |
| test_unseen_freq (65/95/130 Hz) | 14.1 | 17.8 | 20.5 | **23.9 ± 0.1** | 19.7 | 25.4 |
| test_unseen_source / fan | 1.2 | 7.0 | 9.5 | **10.8 ± 0.1** | 9.6 | 11.8 |

Fault-class F1 on `test_main`: Transformer 0.79 ± 0.02 (BiGRU 0.53); on the fan it stays low (0.16). The version 1 run
below gave nearly the same Transformer numbers (15.2 / 23.7 dB), so the frequency overlap did not inflate them.

## 6. Historical results (protocol v1)

The results below were measured using the earlier generator protocol (±20% frequency
jitter). That caused the held-out nominal frequency bands to overlap the training
bands, so the `test_unseen_freq` result is not a valid unseen-frequency measurement.
The checkpoints have since been retrained on version 2 (section 5). The table is retained only as a historical
record of the earlier runs.

The evaluator reports per-class Fault F1 and boundary precision/recall at a 100 ms
tolerance, plus mean absolute error for matched boundaries. Continuous attitude drift is
measured by overlap-adding predictions on an 80-second contiguous test segment and
integrating the body gyro from the ground-truth initial quaternion at 5 dB SNR; the integrated
attitude is compared with ground truth at 1, 10, and 80 seconds. These metrics are
implemented in `scripts/quick_eval.py`, but valid v2 benchmark values still require
retraining the models.
SNR gain in dB (higher is better), mean ± std over the 3 seeds; baselines from Deliverable 2:

| Test set / case | Notch + low-pass | CNN autoencoder | **Transformer** |
|---|---|---|---|
| test_main / time_varying | 12.6 | 15.3 | **22.3 ± 0.1** |
| test_main / overlap | 2.9 | 7.8 | **12.2 ± 0.1** |
| test_main / broadband | 9.3 | 14.9 | **17.5 ± 0.4** |
| test_main / real_source | 8.8 | 14.0 | **16.0 ± 0.3** |
| test_unseen_freq / time_varying | 13.6 | 16.3 | **23.7 ± 0.1** |
| test_unseen_source / fan | 1.2 | 6.5 | **10.9 ± 0.1** |
| test_unseen_source / Mendeley | 9.3 | 15.6 | **16.9 ± 0.3** |

RMSE on `test_main`, all cases: accelerometer 1.82 ± 0.03 m/s², gyro 2.54 ± 0.03 rad/s. With no filter these are
about 9.8 m/s² and 15.1 rad/s.
Fault F1 (Fault class) on `test_main`: 0.73 ± 0.03 overall (time_varying 0.78, overlap 0.54, broadband 0.64,
real_source 0.78); on the unseen fan source only 0.16.

What this shows:
* The largest gain over the CNN is in the **overlap** case (+4.4 dB) and in the **time-varying** case
  (+7 dB). Both depend on context over the whole window, which is what attention adds.
* The earlier `test_unseen_freq` value cannot support a generalization claim because the
  old train/test fundamental-frequency ranges overlapped.
* The **unseen fan source** is the weakest denoising case (10.9 dB) and the Fault head fails there (F1 0.16): the fan
  set has a different kind of fault signature than anything in training.
* The 3 seeds differ by at most 0.4 dB, so the ranking is not luck.

## 7. Limitations (my paragraph)
The Fault head overfits: training cross-entropy goes to 0 and validation cross-entropy rises, and its F1 on a
fault source it has never seen (fan) is poor. There are only 2553 training windows, and they are fixed. Generating
new vibration for each epoch with `inject()` (on-the-fly augmentation), label smoothing, or a smaller Fault head would
probably help. We kept the fixed shards so that every model is compared on the same data. The model is also trained
and evaluated only on windows of 1.07 s; using it on a continuous stream would need overlap-add of windows, which we
did not test.

---

## Defense notes: why each part is there
* **Why a conv stem before the Transformer?** Local oscillations are best seen by convolutions, and it cuts the
  sequence from 1024 to 256 tokens (attention cost ∝ length², so 16× cheaper). A Transformer over the raw 1024
  samples would not fit the 40-minute budget.
* **Why 4 layers / 8 heads / width 256?** The size the team agreed on. 8 heads of 32 dimensions each can follow different
  patterns (for example one head per harmonic or axis). 4 layers are enough for the attention to cover the full window several
  times. 3.8 M parameters for 2.5 k windows is already large, as the Fault-head overfitting shows.
* **Why pre-norm (LayerNorm before attention)?** Training is more stable, especially at lr 1e-3 with mixed precision.
* **Why a learned position embedding?** Attention is order-blind; the window has a fixed length, so a learned
  embedding per position is the simplest option.
* **Why skip connections in the decoder?** Downsampling loses the exact timing of each sample. The skips give it back,
  so the output can follow fast motion.
* **Why predict the vibration and subtract it (residual)?** The clean motion is mostly already in the input. Learning
  only the part to remove is easier, and at initialization the model is close to the identity.
* **Why the frequency loss?** MSE alone can leave a small periodic residue at the vibration frequency. In the spectrum
  that residue is a clear peak, so the STFT term removes it. Selima's ablation 1 tests whether it matters.
* **Why log magnitude?** Spectral magnitudes span several orders of magnitude; the log keeps the vibration peak
  from dominating the loss.
* **Why class weights?** Fault is the minority class (about 1/3 of samples); without weights the head would
  predict Normal more often.
* **Why the curriculum (easy windows first)?** At -5 dB the vibration is larger than the motion. Starting with
  windows of 5–15 dB lets the model first learn what motion looks like. The jump in the training curves at epoch 6 is
  the switch to all windows.
* **Why AdamW + warm-up + cosine?** Transformers are sensitive to large early updates (warm-up avoids them). Cosine
  decay lets training settle at the end (the curves flatten at epochs 100–120).
* **Why gradient clipping?** Low-SNR windows give occasional very large errors; clipping keeps one batch from
  destabilizing training.
* **Why select on the denoising loss?** See section 4: the Fault term overfits and was stopping training too early.
* **Why 3 seeds?** To show the result is not luck: the spread is 0.1–0.4 dB, much smaller than the gap to the
  baselines (2–7 dB).
* **Why normalized in, physical units out?** Channels have very different scales (m/s² vs rad/s); normalizing gives
  each one equal weight in the loss. Results are reported in physical units so they mean something physically.
