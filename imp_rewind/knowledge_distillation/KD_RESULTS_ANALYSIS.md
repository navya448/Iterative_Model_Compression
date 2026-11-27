# Knowledge distillation and the rewind formula: analysis of the results

Data: commit `a1a8b1d` (27 Nov 2026), 14 IMP chains, 122 rounds and 398 rewind trials on CIFAR-10. The automatically generated tables are in [`analysis/summary.md`](analysis/summary.md). This document reads them, adds checks the script does not run, and points out where the generated numbers are misleading. What each job does is described in [JOBS.md](JOBS.md).

## Summary

1. **KD makes retraining cheaper. It does not make the pruned network better.** On ResNet-20, KD allows a later rewind in 13 of the 16 paired rounds where both chains retrained. The mean gain is **+11 epochs**, and it is nearly the same in each seed (+11.8, +11.2, +10.5). On those rounds KD used 23% fewer search epochs and 41% fewer retraining epochs at t\*. Accuracy at full budget (t = 2) is unchanged (−0.02 pp), and so is test accuracy (+0.05 pp).
2. **The mechanism is a smaller κ.** With KD, accuracy falls about half as fast as the rewind moves later (mean κ 0.0095 vs 0.0166, lower in every round), and κ barely depends on pruning damage. `k_damage` falls from 0.008 [0.006, 0.012] to 0.002 [0.001, 0.003]; the CIs do not overlap. This is the clearest parameter-level effect in the data.
3. **The data cannot answer the professor's question about whether a2 is 0 under KD.** `c_parent` (a2) is indistinguishable from 0 under **both** CE and KD. That is because IMP keeps every parent within the tolerance of the dense model, so the parent deficit varies by only ~0.2 pp (SD), which is less than the noise of the validation set (0.4 pp).
4. **Transfer: one pooled fit is the best predictor for a new model. The structure-based meta-model does not work yet.** The pre-registered `ln/d_flops/kl` global fit predicts t\* with 9.8 epochs MAE on rounds that need retraining, against 12.0–12.6 for a constant guess. The meta-model is worse (17.2), almost entirely because it predicts "unrecoverable" for every VGG-11 round (error 74 epochs). It extrapolates a slope fitted on ResNets over z = 1.8–2.9 to z = 5.3.
5. **The reported `gap_closed_by_b = 0.85` is an artifact.** The "own fit" upper bound (d) is *worse* than the global fit (a), so the formula's denominator is negative. Read the raw MAEs instead: the meta-model makes predictions worse by 4 epochs, it does not close 85% of a gap.
6. **Within the ResNet family, structure plus the probe does help** (a post-hoc slice; treat it as a hypothesis). For the old formula, `pp/d_global/acc`, the error falls from 11.4 (global) to 4.9 epochs (structure + probe).
7. **Three measurement problems limit everything above:** a noisy recovery target, t\* hitting its ceiling at 78, and chains whose length depends on how lucky the dense model's val accuracy was. See §1.

---

## 0. What the data contains

| Model | Seeds | Chains | Finished all 10 rounds | Rounds | Trials |
|---|---|---|---|---|---|
| ResNet-20, CE | 3 | 3 | 0 | 27 | 112 |
| ResNet-20, KD | 3 | 3 | 1 | 28 | 117 |
| ResNet-32, KD | 2 | 2 | 0 | 16 | 55 |
| ResNet-44, KD | 2 | 2 | 0 | 17 | 44 |
| ResNet-56, KD | 2 | 2 (seed 2 unfinished) | 0 | 14 | 40 |
| VGG-11, KD | 2 | 2 | 2 | 20 | 30 |

Of the 122 rounds:

- **46 needed no retraining.** The pruned and BN-recalibrated model already met the target, so t\* = 80.
- **66 recovered with retraining.** These are the only rounds that carry information about t\*.
- **10 were unrecoverable.** Even the full budget (t = 2) missed the target, and the chain stopped.

ResNet-56 seed 2 was in round 6 when the data was pushed. Results for ResNet-56 will change once it finishes.

---

## 1. Measurement issues to understand first

### 1.1 The recovery target is about as tight as the validation noise

The validation set has 5,000 images. At about 9% error, one accuracy measurement has a standard error of `sqrt(0.09·0.91/5000) ≈ 0.40 pp`. The tolerance (`err_dense × 0.055`) is:

| Setting | Tolerance (pp) | Val SE (pp) |
|---|---|---|
| ResNet-20 | 0.51 | 0.41 |
| ResNet-32 | 0.45 | 0.39 |
| ResNet-44 | 0.44 | 0.38 |
| ResNet-56 | 0.43 | 0.38 |
| VGG-11 | 0.50 | 0.41 |

So "recovered or not" is decided within about one standard error. Two consequences:

- **Individual t\* values are noisy.** Near the boundary, a trial can pass or fail by chance. The binary search then jumps by up to half its bracket.
- **Winner's curse.** The chain keeps a trial *because* it passed on the val set, so its val accuracy is biased upward. The kept models are typically 0.5–0.8 pp worse on test than on val (e.g. ResNet-20 seed 1 CE, last round: val 90.54, test 89.75). Part of this gap is already in the dense models (0.2–0.6 pp for most seeds), but selection adds to it.

### 1.2 The target depends on one lucky or unlucky dense measurement

The target is computed from the dense model's single val accuracy. When that number is high by chance, every later round must reach a level the architecture does not really achieve:

| Run | Dense val | Dense test | Val − test | Last OK round |
|---|---|---|---|---|
| ResNet-32 seed 1 | **92.58** | 91.29 | **1.29** | **5** |
| ResNet-44 seed 1 | 92.16 | 91.30 | 0.86 | **6** |
| ResNet-56 seed 1 | 92.00 | 91.37 | 0.63 | 8 |
| ResNet-32 seed 2 | 91.36 | 91.16 | 0.20 | 9 |
| ResNet-44 seed 2 | 91.86 | 91.45 | 0.41 | 9 |

The two shortest chains are the two with the largest val−test gap. ResNet-32 seed 1 is the clearest case. Its round 6 failed with only 2.2 pp of pruning damage, while seed 2 recovered from 4.8 pp in round 8. This matters for the analysis. These short chains have only 16 trials each, they are half of the data for their model, and they wreck that model's "own fit" (§5).

### 1.3 t\* is capped at 78

After the probe at t = 66 succeeds, bisection can reach t = 78 at most (resolution 2, and t = 80 is never trained). **21 of the 66 retraining rounds (32%) ended at exactly 78.** For these, the true value is "somewhere in [78, 80)". They are treated as exact, which compresses the high end. Most of them are in the deeper ResNets and VGG-11, so the cap affects the cross-model comparison more than the CE-vs-KD comparison.

### 1.4 Rounds within a chain are not independent

Each round inherits its parent from the previous one. p-values computed over rounds (such as the sign test in §2) overstate the evidence. The stronger evidence is **consistency across seeds**.

### 1.5 `final_sparsity` in `runs_overview.csv` is one round too high for stopped chains

The column takes the maximum over all rounds, including the round that failed. The sparsity actually reached is in the "Last OK round" column of [JOBS.md](JOBS.md#imp-chains). For example, ResNet-20 seed 1 KD shows 0.83, but it reached 0.79.

---

## 2. CE vs KD on ResNet-20

![t* by round](analysis/figures/tstar_by_round.png)

### 2.1 t\*: KD allows a later rewind

The overview reports `mean_d_t_star = +7.74` over 26 paired rounds. That figure includes rounds 1–3, where both methods needed no retraining (Δ = 0 by construction), and it skips rounds where one chain had stopped. Restricted to the **16 rounds where both chains retrained and recovered:**

| | Value |
|---|---|
| Mean Δt\* (KD − CE) | **+11.1 epochs** (median +10) |
| KD later / equal / earlier | 13 / 2 / 1 |
| Per seed | +11.8 (n = 5), +11.2 (n = 5), +10.5 (n = 6) |
| Sign test, Wilcoxon | p = 0.002, p = 0.004 (optimistic, see §1.4) |
| Search epochs on these rounds | CE 3,645 → KD 2,799 (−23%) |
| Retraining epochs at t\* | CE 436 → KD 258 (−41%) |

The near-identical effect in all three seeds is convincing on its own. The gap opens from round 4 on and is largest in rounds 5–7 (60–80% sparsity). There KD's t\* is often 15–40 epochs later. Example: seed 3, round 7: CE 32, KD 73.

Over whole chains, the total search cost is less clearly lower (CE 4,093 vs KD 3,649 epochs). KD chains in seeds 2 and 3 went one round further and spent epochs there.

### 2.2 Capacity: no change

| | KD − CE |
|---|---|
| Val accuracy at t = 2 (full retraining) | **−0.02 pp** |
| Test accuracy of the kept model, paired rounds | +0.05 pp |
| Last round reached (sparsity) | KD 79.0 / 86.6 / 89.3%, CE 83.2 / 79.0 / 86.6%. KD deeper in 2 of 3 seeds; mean 85.0% vs 82.9% |

KD does not raise the best accuracy a pruned ResNet-20 can reach. It gets there with far less retraining. The extra depth reached is weak evidence (one round, 2 of 3 seeds) and consistent with noise.

### 2.3 Why: κ is halved and almost independent of damage

κ fitted per round (the slope of `ln(err)` against the budget clock, rounds with 3+ trials):

| Round | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|
| CE | 0.0063 | 0.0114 | 0.0129 | 0.0195 | 0.0139 | 0.0303 | 0.0360 |
| KD | 0.0022 | 0.0061 | 0.0071 | 0.0092 | 0.0131 | 0.0131 | 0.0143 |

KD's κ is lower in every round. Under CE, κ also grows steeply with sparsity (×6 from round 3 to round 9); under KD it levels off at about 0.013–0.014.

The fitted parameters show the same thing:

| Parameter | Variant | CE [95% CI] | KD [95% CI] |
|---|---|---|---|
| `k_damage` | `ln/d_flops/kl` | 0.008 [0.006, 0.012] | **0.002 [0.001, 0.003]** |
| `k_damage` | `pp/d_global/acc` | 0.084 [0.066, 0.111] | **0.026 [−0.013, 0.031]** |
| `k0` | `ln/d_flops/kl` | −0.003 [−0.010, 0.006] | 0.001 [−0.002, 0.007] |
| `c0` | `ln/d_flops/kl` | −0.063 | −0.061 |
| `c_density` | `ln/d_flops/kl` | 0.071 [0.057, 0.130] | 0.064 [0.050, 0.124] |

The capacity terms (c0, c_density) are the same under both losses. The difference is all in κ, and mostly in its damage slope. The correlation between per-round κ and `D_kl` falls from 0.53 (CE) to 0.30 (KD).

**Interpretation.** With CE, a heavily damaged network has to rediscover the decision boundaries from hard labels, which needs the high-LR phase, so damage forces an early rewind. With KD, the teacher's soft targets give the student those boundaries directly, so the low-LR epochs are enough even after large damage. The clearest case is seed 3, round 8 under KD: 10.4 pp of damage, and it still recovered with t\* = 50.

**A side effect worth noting.** At the same round, KD chain models lose *more* accuracy when pruned: in rounds 5 and later, `D_acc` is 3.1 vs 2.0 pp and `D_kl` is 0.127 vs 0.077. A plausible reason is that KD parents were rewound later, so they had less high-LR retraining and sit in a sharper region. They recover faster anyway. This is a hypothesis; the data does not test it directly.

### 2.4 Does a2 (c_parent) go to 0 under KD? The data cannot tell

| Variant | CE c_parent [CI] | KD c_parent [CI] |
|---|---|---|
| `pp/d_global/acc` | 0.068 [−0.636, 0.633] | 0.109 [−0.364, 0.618] |
| `ln/d_flops/kl` | −0.161 [−0.753, 0.278] | 0.112 [−0.366, 0.496] |

Both CIs contain 0 under **both** methods, and they are wide. The reason is the design. A parent must have met the target, so its deficit to dense is at most the tolerance:

| Setting | Parent deficit, mean ± SD (pp) | Range |
|---|---|---|
| ResNet-20 | 0.25 ± 0.20 | −0.22 to 0.52 |
| ResNet-32 | 0.18 ± 0.21 | −0.22 to 0.46 |
| ResNet-44 | 0.13 ± 0.22 | −0.26 to 0.42 |
| ResNet-56 | 0.23 ± 0.19 | −0.10 to 0.44 |
| VGG-11 | 0.12 ± 0.16 | −0.12 to 0.40 |

The regressor varies less than the noise in a single val measurement (0.4 pp), so its coefficient is fitted mostly on noise. To test a2, the parent deficit has to vary on purpose; see §7.

---

## 3. Across architectures (KD)

| Model | Rounds with no retraining | Mean κ per round | Last OK sparsity (seeds) | Search epochs (seeds) |
|---|---|---|---|---|
| ResNet-20 | 7 / 28 | 0.0095 | 79.0, 86.6, 89.3% | 1018, 1537, 1460 |
| ResNet-32 | 5 / 16 | 0.0120 | 67.2*, 86.6% | 411*, 1196 |
| ResNet-44 | 7 / 17 | 0.0112 | 73.8*, 86.6% | 411*, 738 |
| ResNet-56 | 6 / 14 | 0.0172 | 83.2%, (67.2%, unfinished) | 893, (224) |
| VGG-11 | **14 / 20** | 0.0093 | 89.3, 89.3% | **315, 333** |

\* shortened by the strict target, §1.2.

- **VGG-11 is in a different regime.** With 9.2 M weights for 45 k images, it loses almost nothing until about 80% sparsity. Both chains finished all 10 rounds, and it used about a quarter of ResNet-20's search compute. Its t\* never fell below 67.
- **Deeper ResNets keep t\* at 76–80 for longer**, with more rounds where no retraining is needed. They fail suddenly, with one large jump in damage (e.g. ResNet-44 seed 2, round 9: 7.2 pp), rather than t\* declining smoothly as in ResNet-20.
- **κ has a similar size everywhere** (0.009–0.017). That supports the pre-registered choice to share k0 across settings.

### Parameters against structure

![parameters vs descriptors](analysis/figures/params_vs_descriptors.png)

| Model | z_overparam | c0 | c_density | c_parent | k0 | k_damage |
|---|---|---|---|---|---|---|
| ResNet-20 | 1.79 | −0.061 | 0.064 | 0.112 | 0.001 | 0.002 |
| ResNet-32 | 2.33 | −0.068 | 0.033 | 0.455 | 0.006 | 0.002 |
| ResNet-44 | 2.68 | −0.123 | 0.093 | 0.164 | 0.010 | −0.001 |
| ResNet-56 | 2.94 | −0.204 | 0.139 | 0.369 | 0.031 | −0.009 |
| VGG-11 | 5.32 | −0.089 | 0.013 | 1.373 | 0.008 | 0.001 |

- **`c_density` is not a linear function of `z_overparam`.** Among the ResNets, it rises with depth (ResNet-32 is the exception, from its short seed-1 chain). VGG-11, much more over-parameterized, has the lowest value. The idea that "more over-parameterized means less sensitive to density" holds *between families* but not *within* the ResNets. A straight line through all five points cannot describe both, and §4 shows what that does to the meta-model.
- **VGG-11's `c_parent = 1.37` should not be trusted.** VGG has the fewest trials (30), only 3 retraining rounds per seed, and the smallest spread in parent deficit.
- **ResNet-56's `k0` and `k_damage`** rest on 1.5 chains (40 trials) and will move when seed 2 finishes.

---

## 4. Which formula variant fits best within a setting

`acc_rmse_in_sample` is 0.13–0.28 pp for **every** variant in every setting. That is below the noise of a single val measurement, so in-sample fit cannot separate the variants. The leave-one-run-out t\* error (`loro_MAE`, in epochs) can:

| Setting | Old `pp/d_global/acc` | Pre-registered `ln/d_flops/kl` | Best variant |
|---|---|---|---|
| ResNet-20 CE | **9.88** | 10.79 | the old one |
| ResNet-20 KD | **6.54** | 7.46 | the old one |
| ResNet-32 KD | 26.50 | **23.07** | any `kl` variant (23.07) |
| ResNet-44 KD | 17.13 | **16.40** | `ln/d_flops/kl` |
| ResNet-56 KD | 1.40 | **1.00** | `kl` variants (1.00) |
| VGG-11 KD | 5.35 | 2.80 | `ln/d_lgeo/kl` (2.70) |

What this shows:

1. **On ResNet-20, the old formula is not beaten.** The differences are about 1 epoch, below the search resolution of 2.
2. **KL damage beats accuracy damage on the over-parameterized models.** On VGG-11 every `kl` variant scores 2.7–2.85, against 5.35–5.8 for `acc` and `relerr`. VGG's accuracy drops are often 0 or negative, within the noise, while the KL rise still registers damage. KL is the more sensitive damage measure when accuracy barely moves. The same ordering, by a smaller margin, holds for ResNet-32, -44 and -56.
3. **The choice of density measure hardly matters.** `d_global`, `d_flops` and `d_lgeo` are within about 1 epoch of each other everywhere. `d_min` is the outlier (worst on ResNet-44 and on ResNet-20 CE).
4. **The ResNet-32 and -44 scores (16–28 epochs, with signed error −27 to −40) are artifacts of the data, not of the formula.** Leaving out seed 2 means fitting on the short seed-1 chain (16 trials). That fit predicts far too early a rewind, often "stop" (t = 2).

---

## 5. Transfer to an unseen model (leave one model out)

![transfer](analysis/figures/transfer_kd.png)

### 5.1 Headline numbers with baselines added

The script reports MAE over all rounds, including the 46 rounds where t\* = 80 is known without any model (the pruned net already meets the target, and every predictor gets those right). The table below adds MAE over the **rounds that needed retraining** and two baselines that use no formula. Both baselines predict 80 when no retraining is needed; otherwise they predict a constant learned from the other models.

| Predictor (`ln/d_flops/kl`) | MAE, all rounds | **MAE, retraining rounds** | Signed error, retraining rounds |
|---|---|---|---|
| (a) global fit on the other 4 models | **5.48** | **9.84** | +3.9 (slightly too late) |
| (b) parameters from structure | 9.57 | 17.18 | −13.0 (too early) |
| (c) structure + this round's probe κ | 8.70 | 15.63 | −13.7 |
| (d) own fit (leave one seed out) | 10.30 | 18.73 | −11.7 |
| Baseline: constant 78 | 6.67 | 11.98 | +12.0 |
| Baseline: median t\* of the other models | 6.81 | 12.23 | +8.0 |
| Baseline: mean t\* of the other models | 7.01 | 12.59 | +1.5 |

For the old formula `pp/d_global/acc`, the corresponding numbers are (a) 13.2, (b) 16.6, (c) 13.3, (d) 20.7 on retraining rounds.

**Reading:**

- Only the **global fit** clearly beats the constant baselines, by 2–3 epochs (about 20%).
- The structure-based predictors (b, c) are **worse than predicting a constant.**
- The pre-registered variant `ln/d_flops/kl` is the best global fit (9.8 vs 13.2 for the old formula). This is the one place in the analysis where the normalized form clearly does better.

### 5.2 `gap_closed_by_b` is misleading

`gap_closed = (a − b) / (a − d)` assumes the own fit (d) is better than the global fit (a). Here d > a for every variant. For `ln/d_flops/kl`: (5.48 − 9.57) / (5.48 − 10.30) = (−4.09) / (−4.82) = **0.85**. The two negative signs cancel, and the "85% of the gap closed" really means "b is 4 epochs worse than a". The same happens in every row, which is why a variant can reach `gap_closed_by_b = 2.02`. **This column should be ignored** until d < a. §7 suggests a fix.

Why d is not an upper bound here: with two seeds, the own fit is trained on **one** chain. For ResNet-32 and -44, that is the short 16-trial seed-1 chain (§1.2), and their d errors are 36 and 31 epochs. The "upper bound" only behaves as one for ResNet-20 (3 seeds) and ResNet-56.

### 5.3 Where the meta-model fails: VGG-11

MAE on retraining rounds, by held-out model (`ln/d_flops/kl`):

| Held out | (a) global | (b) structure | (c) structure + probe | (d) own |
|---|---|---|---|---|
| ResNet-20 | 13.5 | 10.6 | 9.7 | 10.2 |
| ResNet-32 | 6.7 | 8.6 | 8.8 | 35.9 |
| ResNet-44 | 8.4 | 6.2 | 4.8 | 30.8 |
| ResNet-56 | 11.7 | 10.0 | **3.1** | 2.5 |
| VGG-11 | **2.7** | **73.8** | **73.8** | 9.3 |

When VGG-11 is held out, the meta-model fits `c_density` as a line over the four ResNets (z_overparam 1.8–2.9, slope positive, §3) and extrapolates it to z = 5.3. That gives a large `c_density`, a "capacity" term above the threshold, and the prediction "unrecoverable, t = 2" for **every** VGG round, each about 74 epochs wrong. These 6 rounds account for most of (b)'s and (c)'s total error. More generally, 18% of all (b), (c) and (d) predictions are exactly t = 2. Once the predicted capacity crosses the threshold, the prediction falls off a cliff, so the formula has no graceful failure mode.

### 5.4 Within the ResNet family, structure and the probe help (post hoc)

Leaving VGG-11 out of the scoring (retraining rounds, ResNets held out one at a time):

| Variant | (a) global | (b) structure | (c) structure + probe | (d) own |
|---|---|---|---|---|
| `ln/d_flops/kl` | 10.84 | 9.28 | **7.51** | 20.21 |
| `pp/d_global/acc` | 11.37 | 8.70 | **4.88** | 21.18 |

Within one architecture family, the descriptor-based parameters beat the pooled fit. Adding the probe's κ for each round cuts the error further, to under 5 epochs for the old formula. On ResNet-56 the probe brings (c) to 3.1, about the own fit's 2.5. This is the most encouraging result for the project's aim, but it is a **post-hoc slice** chosen after seeing the VGG failure. The probe succeeded in only 39% of ResNet-20 rounds but 71–100% for the larger models, so the κ it gives is better identified on the larger models. Confirming this needs more ResNet-family settings (e.g. ResNet-110 or wide ResNets).

---

## 6. Conclusions

| Question | Answer from this data | Confidence |
|---|---|---|
| Does KD change t\*? | Yes: about 11 epochs later on ResNet-20, consistent across 3 seeds | High |
| Does KD change capacity (accuracy at full budget)? | No (−0.02 pp) | High |
| Which formula terms change under KD? | κ (halved), especially `k_damage` (about ¼). c0 and c_density do not change. | High |
| Does a2 (c_parent) drop to 0 under KD? | Can't tell: it is ~0 under CE too, and the design can't measure it | n/a; needs a new design |
| Normalized `ln` form vs old `pp` form | Same within a setting; `ln/d_flops/kl` transfers better as a pooled fit | Medium |
| KL vs accuracy as the damage measure | KL is better for over-parameterized models (VGG: 2.8 vs 5.4 epochs) | Medium |
| Can parameters be predicted from structure? | Not across families (fails on VGG). Possibly within ResNets, especially with the probe. | Low (5 settings, post-hoc slice) |

---

## 7. Recommended next steps

In order of value per GPU hour:

1. **Finish ResNet-56 seed 2** by running `python run_all.py` again; it resumes in round 6. Then re-run `analyze_kd.py`. This is free and stabilizes the ResNet-56 parameters.
2. **Make the target less noisy.** Set `target` from the dense model's val accuracy averaged over the last 5 epochs (75–80, where LR is 0.001 and the weights barely move), rather than from epoch 80 alone. A slightly looser `rel_tol` (e.g. 0.08) would also help. Either change prevents chains like ResNet-32 seed 1 from stopping early by chance. This needs a fresh `runs_dir`, so apply it to new runs only.
3. **Add a third seed for ResNet-32 and ResNet-44** (`"seeds": [3]` in a new stage). This gives each model a usable own fit and makes (d) a real upper bound.
4. **Fix the analysis script:**
   - Report MAE on retraining rounds and the constant baseline next to the predictors in `summary.md`.
   - Report `gap_closed` only when `d_own_fit < a_global`; otherwise show "n/a".
   - Make `final_sparsity` in `runs_overview.csv` the sparsity of the last *recovered* round.
   - Mark t\* = 78 as censored (≥ 78) and consider a censored (Tobit-style) fit.
5. **Stop the meta-model from extrapolating.** Clamp each predicted parameter to the range seen in training, or fall back to the global fit when the held-out descriptor lies outside the training range. Covering the gap between z ≈ 3 and 5.3 (wide ResNets, VGG-13/16) would test whether `c_density` vs over-parameterization is really nonlinear.
6. **To actually test a2,** vary the parent deficit on purpose. For example, in some rounds keep a parent that *misses* the target by 0.5–2 pp (a trial between t_min and t\* that failed), and continue the chain from it. Only then does the parent term have enough spread to be estimated.
7. **Report the KD result as the main finding:** retraining compute 23–41% lower at equal accuracy, explained by κ being halved and losing its dependence on damage. It is consistent across seeds and does not depend on the transfer question.
