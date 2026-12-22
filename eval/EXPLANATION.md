# Hana's part, explained: evaluation and drone test

> **Update, 22 Dec 2026: all models retrained on the corrected data (±5% frequency jitter).** The numbers in the text
> below come from the first run on the old ±20% data. The tables in `tables/` and the figures in `figures/` are now the
> retrained ones. What changed: main-test SNR gain Transformer 15.3 ± 0.0 dB (was 15.2), BiGRU 16.1 (same), CNN 12.0
> (was 12.3); unseen frequencies Transformer 23.9 (was 23.7), BiGRU 20.5 (was 21.4), CNN 17.8 (was 20.7); Fault F1 on
> the main test Transformer 0.79 (was 0.73), BiGRU 0.53 (was 0.42); boundary timing Transformer 28 ms and 77% within
> 100 ms, BiGRU 111 ms and 34%. The conclusions hold: the BiGRU still removes slightly more vibration on the main test,
> the Transformer still leads on new frequencies, on the fan and on faults. The two ablations were also trained
> (`results/ablation_summary.csv`): without the frequency loss the main-test gain drops to 13.6 dB; without the Fault
> head it rises to 16.3 dB. Drone test, 10 s tilt error on the mixed condition: shaken 7.0°, filter 3.5°, CNN 33.1°,
> BiGRU 37.6°, Transformer 21.2°; with the offset corrected CNN 8.6°, BiGRU 7.9°, Transformer 8.2°, so after
> retraining the corrected networks no longer beat the filter at 10 s (at 80 s the corrected Transformer, 18.2°, does
> beat the filter, 24.5°).


This note walks through each piece of work: what it does, why we need it, how it works, and what the results show.
The numbers come from the files in `tables/` and `results/`, and `run_all.sh` regenerates all of them.
The last two sections are written so you can adapt them for the **Results** and **Limitations** sections of the report.

**Models evaluated**

| model | from | runs | parameters | Fault head |
|---|---|---|---|---|
| Transformer | Youssef, `transformer_seed{0,1,2}.pt` | 3 seeds | 3.84 M | yes |
| BiGRU | Selima, `bigru_seed42.pt` | 1 (seed 42) | 0.53 M | yes |
| CNN autoencoder | Selima, `cnn_ae_seed42.pt` (team loss) | 1 (seed 42) | 0.12 M | no |
| CNN AE (D2) | Deliverable 2 `cnn_ae_best.pt` (MSE only) | 1 | 0.12 M | no, tables only |
| Notch + low-pass | classical reference | – | – | no |
| No filter | the corrupted signal as is | – | – | no |

The two Transformer ablations (no frequency loss, no Fault head) were never trained. Selima's notebook skipped them
because it could not find Youssef's model file. If they are ever trained, add their `.pt` files to `run_all.sh` and they
appear everywhere without any code change.

> **Read this first: the BiGRU changes the story.** The task sheet's planned story was "the Transformer's value is in the
> overlap case and low-SNR windows". With the BiGRU included, that is **no longer true for denoising**. The BiGRU
> removes slightly more vibration than the Transformer on test_main (16.1 vs 15.2 dB), including the overlap case
> (12.7 vs 12.2 dB). The Transformer's real advantages are **generalization** (unseen frequencies and the unseen fan
> source), **fault segmentation** (F1 0.73 vs 0.42, boundaries 30 ms vs 75 ms) and seed-to-seed stability. Share this
> with the team before the report is written, because it changes the conclusion. Section 3 and the draft Results text
> below are written with this in mind.

---

## 0. Before evaluating: rebuilding the test data

**What.** I rebuilt the five datasets (train, val, test_main, test_unseen_freq, test_unseen_source) from the clean
drone signal and Youssef's vibration library, using `scripts/build_data.py` from the hand-over.

**Why.** The shards themselves were not shared, only their metadata. Every result has to be computed on exactly the
windows the team agreed on.

**Result.** The script checks the rebuilt sets against Selima's `meta_*.csv` and `norm_stats.npz`, and all five
matched row for row (same windows, same cases, same SNRs, same seeds). The test sets hold 612 windows each, or 1,836
in total, all taken from flight time never used for training.

**Protocol warning.** Aymen's repository README says the generator frequencies were later changed to ±5% jitter
(the old ±20% train and test ranges overlapped), and it calls the current checkpoints "legacy". Every number here uses
the current checkpoints and the current data. If the team retrains on the new protocol, run `run_all.sh` again. If not,
the unseen-frequency result needs that caveat in the report.

---

## 1. `evaluate.py`: measuring every model the same way

**What it does.** It loads a checkpoint, runs the model on the three test sets, converts the output back to real
units (m/s² for the accelerometer, rad/s for the gyro) and writes one file per run, `results/{model}_seed{S}.csv`.
It also writes one row per window to `results/windows/`, which the overlap analysis uses.

**Why.** Team rule 2 says models train on normalized data, but we report real units. Team rule 4 says each run writes
its own file, so two Colab sessions never overwrite each other. One script that handles every model is what makes the
comparison fair.

**How.**
* **Loading:** it reads Youssef's checkpoint format (`model_name`, `model_kwargs`, weights, normalization stats)
  through his model registry. It reads Selima's notebook format (`model_class`, `state_dict`, normalization stats)
  using her own CNNAE and BiGRUDenoiser classes, copied from her notebook. The old Deliverable 2 CNN is a bare state
  dict, so `evaluate.py` recognises it and wraps it in the shared format.
* **Real units:** input → `(x − mean) / std` → model → `× std + mean`.
* **Metrics**, per test set and per case:
  * **RMSE**: the typical size of the error left after cleaning, separately for the accelerometer and the gyro.
  * **SNR gain (dB)**: `10·log10(‖input − clean‖² / ‖output − clean‖²)`, which is how many decibels of vibration were
    removed. 0 dB means nothing changed, +10 dB means the error energy dropped 10 times, and a negative value means
    the method made things worse. This is the same definition as Deliverable 2, so the old baseline numbers are
    directly comparable.
  * **Fault F1**: per-sample F1 for the Normal and Fault classes, for models that have a Fault head.
  * **Boundary error**: for every moment where the true label switches Normal↔Fault inside a window, it measures how far
    (in ms) the nearest predicted switch is. Before boundaries are found, the predicted label is smoothed with a 53 ms
    majority vote so that one-sample flicker doesn't count as a boundary. It reports the median error and the share of
    boundaries found within 100 ms.
* **Sanity check from the task sheet** ("identical numbers = wrong checkpoint"): every run stores a fingerprint of its
  outputs, and `merge_results.py` warns if two runs match. Currently no two runs match.

**Check that it is right.** The notch + low-pass and D2 CNN numbers match the Deliverable 2 `baseline_table.csv` to the
last digit. The Transformer numbers match Youssef's `quick_summary.csv`, and the CNN and BiGRU numbers match Selima's
own quick check (for example 19.68 dB and 20.61 dB on time_varying).

## 2. The classical filter (the reference to beat)

**What.** For each window and each of the 6 channels, it finds the strongest spectral peak between 3 and 450 Hz, cuts
it with a notch filter (Q = 15), then applies a 4th-order 25 Hz low-pass. Both filters run forwards and backwards,
so they add no delay.

**Why.** This is what a flight controller would do without deep learning. If a neural network can't beat it, the
network isn't worth its cost. It is also a bug detector: the task sheet says that a learned model much worse than this
filter on the easy cases usually means a bug. Every learned model beats it in every case, so no bug is suspected.

**What it shows.** It works well when the vibration sits far above the motion (time_varying: 12.6 dB, unseen
frequencies: 13.6 dB). It nearly fails in the overlap case (2.9 dB) and on the unseen fan source (1.2 dB), because
there the vibration sits inside the 0–25 Hz band that the low-pass has to keep.

## 3. `merge_results.py`: the report tables

This script merges every run into `results/all_results.csv` and writes the tables in csv, Markdown and LaTeX
(`tables/table_snr_gain`, `table_rmse`, `table_fault`), with mean ± std over seeds. It also draws
`figures/snr_gain_by_case.png`.

**Main table: SNR gain in dB (higher is better; best learned model in bold)**

| test set | case | Notch + low-pass | CNN AE | BiGRU | Transformer (3 seeds) |
|---|---|---|---|---|---|
| test_main | time_varying | 12.6 | 19.7 | 20.6 | **22.3 ± 0.1** |
| test_main | overlap | 2.9 | 8.1 | **12.7** | 12.2 ± 0.1 |
| test_main | broadband | 9.3 | 17.7 | **20.2** | 17.5 ± 0.4 |
| test_main | real_source | 8.8 | 17.0 | **18.0** | 16.0 ± 0.3 |
| test_main | all cases | 6.4 | 12.3 | **16.1** | 15.2 ± 0.1 |
| test_unseen_freq | time_varying (65/95/130 Hz) | 13.6 | 20.7 | 21.4 | **23.7 ± 0.1** |
| test_unseen_source | fan (never seen) | 1.2 | 6.8 | 9.6 | **10.9 ± 0.1** |
| test_unseen_source | Mendeley (held-out recordings) | 9.3 | 18.2 | **20.5** | 16.9 ± 0.3 |
| test_unseen_source | all | 3.7 | 9.6 | 12.4 | **13.0 ± 0.1** |

The D2 CNN (MSE only) is in `tables/table_snr_gain.md`. It scores 11.2 dB on test_main, so training the same CNN with
the team loss gained about 1–4 dB per case.

In real units on test_main, the gyro error drops from 15.1 rad/s (no filter) to 7.2 (notch), 3.5 (CNN), 2.5
(Transformer) and 2.2 rad/s (BiGRU). The accelerometer error drops from 9.8 to 4.8, 2.6, 1.8 and 1.8 m/s².

**How to read it honestly.**
* **The BiGRU is the best denoiser on the main test set.** It wins 4 of the 5 test_main rows, overlap included,
  with a seventh of the Transformer's parameters.
* **The Transformer generalizes better.** It is best on the two held-out conditions that test generalization: unseen
  frequencies (+2.3 dB over the BiGRU) and the never-seen fan source (+1.3 dB). It is also best on time-varying RPM
  (+1.7 dB). This fits the idea that attention sees the whole 1.07 s window at once, which helps it follow a drifting
  RPM, but no ablation was run to prove it.
* **The comparison is not perfectly even.** The BiGRU and CNN are single runs; the Transformer is a mean over 3 seeds
  (spread 0.1–0.4 dB, so one BiGRU run could also be a lucky or unlucky seed). Selima's notebook also implements the
  frequency loss as a whole-window FFT instead of Youssef's STFT, and uses its own training schedule, so the "same loss"
  rule is only approximately met.

**Fault segmentation**

| test set / case | Transformer F1 Fault | BiGRU F1 Fault | Transformer boundary error (median, found ≤ 100 ms) | BiGRU boundary error |
|---|---|---|---|---|
| test_main, all | **0.73 ± 0.03** | 0.42 | **30 ms, 73 %** | 75 ms, 49 % |
| test_main, time_varying | **0.78** | 0.34 | **21 ms, 87 %** | 78 ms, 51 % |
| test_main, overlap | **0.54** | 0.31 | **41 ms, 56 %** | 68 ms, 47 % |
| test_unseen_freq | **0.69** | 0.30 | **22 ms, 84 %** | 83 ms, 48 % |
| unseen fan source | 0.16 | **0.41** | n/a | n/a |
| unseen Mendeley | **0.83** | 0.59 | n/a | n/a |

The Transformer's Fault head is clearly better everywhere except on the fan source, where it fails (0.16). Boundary
error only exists for generator faults, where the label changes inside a window. Real-source windows carry one label for
the whole window (from the bearing's health condition), so they have no boundary.

## 4. Overlap analysis (the key figure): `figures/overlap_analysis.png`

**What.** Every test window gets one number: how strong the vibration is compared with the drone's own motion
**inside the motion band (1–20 Hz)**, in dB. Windows from all three test sets are grouped into 10 dB bins, and for each
method the figure plots (a) the median SNR gain and (b) the error left inside 1–20 Hz relative to the motion there.
In panel (b), 0 dB means the leftover error is as large as the motion itself, so the motion is no longer usable.
The bottom strip shows how many windows of each case fall in each bin.

**Why.** A per-case average hides where a method breaks. This figure shows, on a continuous axis, how each method
behaves as the vibration moves into the motion's own band.

**How.** The vibration is `input − clean` and the motion is `clean`. Their power in 1–20 Hz comes from a
Hann-windowed periodogram (0.94 Hz resolution), and the ratio is averaged over the 6 channels. Seeds of the same model
are averaged per window before the median is taken.

**What it shows.**
* **This confirms the report's physical story.** In the 20–200 Hz cases, the vibration sits about **37 dB above the
  motion in its own band** (median, 25–480 Hz: time_varying 36.8 dB, broadband 36.6 dB, Mendeley 36.6 dB) but 12–29 dB
  *below* the motion inside 1–20 Hz (medians). That is why a low-pass does well there. The overlap case sits at 0 dB in
  the motion band. The fan source sits at **+1 dB**: most of its energy is inside the motion band, which explains why
  every method struggles on it.
* **Where each method breaks** (panel b, error reaches the motion level): the classical filter at about **0–5 dB**
  (no better than doing nothing once the vibration overlaps), the CNN at about **5–10 dB**, the Transformer at about
  **10–15 dB** and the BiGRU at about **15 dB**. Past that point every method leaves an error larger than the motion:
  when the vibration is 10–30× stronger than the motion in the same band, separating them from IMU data alone is not
  possible. This is the honest failure case to report.
* **Middle versus ends.** The BiGRU has the highest SNR gain in the middle of the range (about −15 to +25 dB). The
  Transformer is best at both ends: far below the motion (−45 dB bin: 18.7 vs 13.3 dB for the BiGRU) and far above it
  (+35 dB bin: 14.6 vs 12.6 dB). The CNN follows the BiGRU but drops to 7–8 dB at the overlap end, and the classical
  filter falls to 2–5 dB at both ends.
* **A side effect at the left end.** When there is almost no vibration in the motion band (below −30 dB), every
  method *adds* some error there. The classical filter adds the most (−14 dB versus −43 dB for the raw input), because
  the 25 Hz low-pass also cuts real motion and the notch sometimes locks onto a motion peak. The Transformer adds the
  least (−32 dB), then the CNN (−27 dB) and the BiGRU (−25 dB). These windows are mostly aggressive manoeuvres.

## 5. Drone test (closed loop): `drone_test.py`

**What.** This test asks: "does cleaning the signal help the drone?" A flight controller finds its attitude by adding
up (integrating) the gyro over time. Any error left in the gyro is integrated too and grows into **drift**. We
integrate the gyro from the true starting attitude and measure how far the estimated **tilt** (roll/pitch, the
direction of the drone's "up" axis) is from the true tilt after 1 s, 10 s and 80 s.

**How.**
* **Flight data:** test blocks 1 and 2, the only stretch of the test split longer than 80 s with no clipped samples
  (119.5 s of real flight that no model was trained on). True attitude comes from the quaternions in
  `person1_outputs.zip`.
* **Shaking:** the team's own `inject()`, window by window (112 windows of 1.07 s), so the models see exactly the
  kind of windows they were tested on. There are six conditions: each case alone, a mixed flight (the case changes
  every window), and the unseen fan source. Each runs with 3 vibration seeds.
* **Signals compared:** corrupted, notch + low-pass, CNN, BiGRU, Transformer (each seed) and the clean target (clean
  motion plus the same sensor noise, which is the best any denoiser could do).
* **Integration:** the same rotation-based integration as Person 1's drift check (`R[k] = R[k−1]·Exp(gyro[k]/fs)`),
  started at 5 different times (0, 10, 20, 30 and 39 s). The table reports the median over vibration seeds, start times
  and model seeds.
* **Pipeline check:** the clean signal drifts only **0.05° / 0.15° / 0.28°** after 1 / 10 / 80 s, so the integration
  and the frame conventions are correct.

**Results: median tilt error in degrees after 10 s** (1 s and 80 s are in `tables/drone_drift.md`)

| condition | Corrupted | Notch + low-pass | CNN | BiGRU | Transformer | CNN + fix* | BiGRU + fix* | Transformer + fix* |
|---|---|---|---|---|---|---|---|---|
| time_varying | 10 | **3.2** | 62 | 54 | 18 | 5.3 | 5.8 | 4.4 |
| overlap | 10 | 11 | 63 | 50 | 40 | 12 | **9.4** | 16 |
| broadband | 8.4 | 4.2 | 61 | 51 | 19 | **3.3** | 5.6 | 8.8 |
| real_source | 7.1 | 6.6 | 54 | 62 | 21 | **3.7** | 7.4 | 5.4 |
| mixed flight | 7.7 | 5.4 | 60 | 60 | 21 | **4.8** | 5.6 | 7.4 |
| fan (unseen) | 22 | 22 | 34 | 56 | 33 | 23 | **12** | 14 |

After 80 s on the mixed flight: corrupted 34°, notch 21°, CNN 73°, BiGRU 89°, Transformer 102°; with the fix
CNN 33°, BiGRU 21°, Transformer 28°. The clean signal gives 0.05 / 0.15 / 0.28° in every condition.
\* "fix" is a diagnostic only, explained below.

**What it shows. This is the surprising result, so explain it carefully.**
* **Removing vibration energy is not the same as helping the attitude estimate.** All three networks cut the gyro
  error from about 4.7 rad/s to about 0.4–1.6 rad/s, but their tilt drifts *more* than the corrupted signal's. Among the
  methods as trained, the classical filter gives the lowest drift.
* **Why: bias.** Vibration is an oscillation with zero average, so when you integrate it, the ups and downs largely
  cancel out (the corrupted signal's average error per window is only about 0.015 rad/s). The networks leave a much
  smaller error overall, but part of it is a **constant offset within each window**: about 0.11 rad/s for the
  Transformer, 0.29 rad/s for the BiGRU and 0.3 rad/s for the CNN. They do this even on a perfectly clean input
  (0.09, 0.12 and 0.13 rad/s). A constant offset does not cancel; it builds up steadily: 0.1 rad/s ≈ 6°/s of drift.
  You can see it in `figures/drone_example.png`, where the Transformer output steps up and down at window edges.
  The classical filter has no such offset, because a low-pass passes the average through unchanged. The Transformer has
  the smallest offset, which is why it usually drifts less than the BiGRU and the CNN after 10 s.
* **Why the training didn't catch it.** The models were trained on normalized signals, where the gyro scale is about
  20 rad/s (the flight log contains flips). An offset of 0.1 rad/s is only 0.005 in those units, so it is invisible to
  the MSE loss, and the frequency losses do not single out the average either.
* **The "mean fix" diagnostic** keeps the model's output shape but replaces its average in each window with the
  input's average (which is unbiased, since vibration averages to zero). It is a post-processing check, not a trained
  model. With it, the drift after 10 s drops by 1.5–12× (mixed flight: CNN 60° → 4.8°, BiGRU 60° → 5.6°,
  Transformer 21° → 7.4°), and a mean-fixed network beats the classical filter after 10 s in every condition except
  time_varying. So most of the drift comes from bias, and the denoised *shape* is genuinely good. The remaining gap
  comes from slower errors inside each window.
* **The overlap and fan cases** drift a lot for every method, which agrees with the overlap analysis: when the
  vibration lives in the motion band, nothing removes it cleanly.

---

## Draft text for the Results section

> We evaluated every model on the three test sets (1,836 windows from flight blocks never used for training) in
> physical units. All learned models clearly beat the notch + low-pass filter (6.4 dB SNR gain on test_main). On the
> main test set the BiGRU removes the most vibration (16.1 dB), ahead of the Transformer (15.2 ± 0.1 dB over 3 seeds)
> and the CNN autoencoder (12.3 dB), and it also leads in the overlap case (12.7 vs 12.2 dB). The Transformer is best
> under distribution shift: on unseen vibration frequencies (23.7 vs 21.4 dB for the BiGRU) and on the never-seen fan
> source (10.9 vs 9.6 dB), as well as on time-varying RPM (22.3 vs 20.6 dB). In the 20–200 Hz cases the vibration sits
> about 37 dB above the motion in its own band, which is why even the low-pass filter remains useful there (12.6 dB on
> time_varying).
>
> The overlap analysis bins every test window by its vibration-to-motion ratio inside 1–20 Hz. The classical filter
> stops helping once the vibration reaches the motion level in that band (about 0 dB). The CNN fails about 5–10 dB
> later, the Transformer about 10–15 dB later and the BiGRU about 15 dB later. Beyond that, no method recovers the
> motion, since the vibration is an order of magnitude stronger than the motion in the same band.
>
> For fault segmentation, the Transformer is clearly better than the BiGRU: Fault-class F1 of 0.73 ± 0.03 versus 0.42
> on test_main, with a median boundary error of 30 ms versus 75 ms (73 % versus 49 % of boundaries found within
> 100 ms). Both degrade in the overlap case, and the Transformer fails on the unseen fan source (F1 0.16).
>
> In the closed-loop drone test, integrating the clean gyro gives 0.28° of tilt drift after 80 s, which validates the
> pipeline. However, better denoising did not translate into lower drift. On a mixed flight, the median tilt error
> after 10 s is 7.7° for the corrupted gyro, 5.4° for notch + low-pass, 21° for the Transformer and about 60° for the
> BiGRU and CNN. We trace this to a small per-window offset in the network outputs (≈ 0.1 rad/s for the Transformer,
> ≈ 0.3 rad/s for the BiGRU and CNN), which integration accumulates, whereas the vibration itself is zero-mean and
> largely cancels out. Replacing the output's per-window mean with the input's mean brings the drift after 10 s on the
> mixed flight down to 4.8° (CNN), 5.6° (BiGRU) and 7.4° (Transformer). This shows that the reconstructed waveforms are
> useful, but that a denoiser needs an explicit bias constraint before it can be placed in front of an attitude
> estimator.

## Draft text for the Limitations section (Hana's paragraph)

> Our metrics measure how much vibration energy is removed, but the drone test shows that this is not what an attitude
> estimator needs most. A constant error of 0.1 rad/s matters more for gyro integration than oscillating errors ten times
> larger, and our losses (computed on signals normalized by a 20 rad/s gyro scale) are nearly blind to it. A loss term on
> the per-window mean or on the integrated angle, or a bias-preserving output layer, would address this. Second, the
> drone test is open loop and uses one 120 s stretch of test flight. It uses no sensor fusion (no accelerometer
> correction, as a complementary or Kalman filter would apply), so absolute drift values are pessimistic. Vibration is
> also injected window by window, so the vibration condition changes every 1.07 s. Third, the team's SNR rule sets a
> vibration floor relative to the training-set RMS, which is dominated by aggressive manoeuvres. In the calm test
> segment, this produces gyro vibration of about 4.7 rad/s, far stronger than on a typical drone, so the drone-test
> numbers describe a severe case. Fourth, the comparison between models is uneven: the baselines are single runs while
> the Transformer has 3 seeds, the baselines' frequency loss and training schedule differ slightly from the
> Transformer's, and the two planned ablations were never trained. So we cannot say which ingredient of the Transformer
> (attention, the frequency loss or the Fault head) is responsible for its better generalization and segmentation, or
> whether a smaller recurrent model could match it with more seeds. Finally, the overlap analysis shows a hard limit:
> once the vibration exceeds the motion by about 10–15 dB inside 1–20 Hz, no method we tested recovers the motion from
> IMU data alone.
