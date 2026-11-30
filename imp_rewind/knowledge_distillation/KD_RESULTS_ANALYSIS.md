# Knowledge distillation and the rewind formula: analysis of the results

Data: commit `eec9a61` (27 Nov 2026), **all 26 jobs complete**: 14 IMP chains, 124 rounds and 406 rewind trials on CIFAR-10. The automatically generated tables are in [`analysis/summary.md`](analysis/summary.md). This document reads them, adds checks the script does not run, and points out where the generated numbers are misleading. §6 asks a separate question: **how well can t\* be predicted at all, and does KD make it easier?** What each job does is described in [JOBS.md](JOBS.md).

## Summary

1. **KD makes retraining cheaper. It does not make the pruned network better.** On ResNet-20, KD allows a later rewind in 13 of the 16 paired rounds where both chains retrained. The mean gain is **+11 epochs**, and it is nearly the same in each seed (+11.8, +11.2, +10.5). On those rounds KD used 23% fewer search epochs and 41% fewer retraining epochs at t\*. Accuracy at full budget is unchanged (−0.02 pp), and so is test accuracy (+0.05 pp).
2. **The mechanism is a smaller κ.** With KD, accuracy falls about half as fast as the rewind moves later (mean κ 0.0095 vs 0.0166, lower in every round), and κ barely depends on pruning damage. `k_damage` falls from 0.008 [0.006, 0.012] to 0.002 [0.001, 0.003]; the CIs do not overlap.
3. **The data cannot answer the professor's question about whether a2 is 0 under KD.** `c_parent` (a2) is indistinguishable from 0 under both CE and KD. IMP keeps every parent within the tolerance of the dense model, so the parent deficit varies by only ~0.2 pp, less than the 0.4 pp noise of the validation set.
4. **t\* is hard to predict because it is hard to measure.** Across a whole round, accuracy changes by only 0.6–1.0 pp between the earliest and the latest rewind, about two standard errors of the validation set. In 22% of neighbouring trial pairs the *later* rewind scored higher. One standard error of val noise corresponds to roughly 13–30 epochs of t\*. Every predictor below is working against this floor.
5. **Before any retraining, the formula is only slightly better than simple rules.** Pooled over all KD runs (leave one run out, rounds needing retraining), the pre-registered `ln/d_flops/kl` formula is off by **9.2 epochs** on average. Predicting each round's median t\* is off by 11.3, and a constant by 12.0.
6. **The probe is what makes t\* predictable.** Adding the κ from the one probe trial (14 epochs) cuts the error to **5.6 epochs**, with 64% of predictions within 4 epochs. A rule that uses only whether the probe recovered gets **6.2**, so most of the gain comes from the probe itself, not from the formula.
7. **KD does not make t\* inherently easier to predict.** On ResNet-20 the formula does better under KD (9.0 vs 13.9 epochs), but the simple round-median rule does worse (13.9 vs 9.4). With the probe, both methods end up at about 8 epochs. KD's flatter accuracy curve (smaller κ) makes each t\* measurement *more* sensitive to noise, not less.
8. **Transfer to an unseen model:** one pooled fit is still the best (9.9 epochs on rounds needing retraining, vs 12.5 for a constant). The structure-based meta-model fails on VGG-11 (74 epochs off). The reported `gap_closed_by_b = 0.81` is an arithmetic artifact (§5.2).

---

## 0. What the data contains

| Model | Chains | Finished all 10 rounds | Rounds | Trials | Last OK round per seed (sparsity) |
|---|---|---|---|---|---|
| ResNet-20, CE | 3 | 0 | 27 | 112 | 8 (83.2%), 7 (79.0%), 9 (86.6%) |
| ResNet-20, KD | 3 | 1 | 28 | 117 | 7 (79.0%), 9 (86.6%), 10 (89.3%) |
| ResNet-32, KD | 2 | 0 | 16 | 55 | 5 (67.2%), 9 (86.6%) |
| ResNet-44, KD | 2 | 0 | 17 | 44 | 6 (73.8%), 9 (86.6%) |
| ResNet-56, KD | 2 | 0 | 16 | 48 | 8 (83.2%), 6 (73.8%) |
| VGG-11, KD | 2 | 2 | 20 | 30 | 10 (89.3%), 10 (89.3%) |

Of the 124 rounds:

- **46 needed no retraining.** The pruned and BN-recalibrated model already met the target, so t\* = 80.
- **67 recovered with retraining.** These are the only rounds that carry information about t\*; all prediction errors below are measured on them.
- **11 were unrecoverable.** Even the full budget (t = 2) missed the target, and the chain stopped.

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

So "recovered or not" is decided within about one standard error. Near the boundary, a trial can pass or fail by chance. The kept models also suffer a winner's curse: they were kept *because* they passed on val, and they are typically 0.5–0.8 pp worse on test than on val (e.g. ResNet-20 seed 1 CE, last round: val 90.54, test 89.75). Part of this gap is already in the dense models (0.2–0.6 pp for most seeds); selection adds to it. §6.1 shows what this noise does to t\*.

### 1.2 The target depends on one lucky or unlucky dense measurement

The target is computed from the dense model's single val accuracy. When that number is high by chance, every later round must reach a level the architecture does not really achieve:

| Run | Dense val | Dense test | Val − test | Last OK round |
|---|---|---|---|---|
| ResNet-32 seed 1 | **92.58** | 91.29 | **1.29** | **5** |
| ResNet-56 seed 2 | **92.36** | 91.41 | **0.95** | **6** |
| ResNet-44 seed 1 | 92.16 | 91.30 | 0.86 | **6** |
| ResNet-56 seed 1 | 92.00 | 91.37 | 0.63 | 8 |
| ResNet-44 seed 2 | 91.86 | 91.45 | 0.41 | 9 |
| ResNet-32 seed 2 | 91.36 | 91.16 | 0.20 | 9 |

**The three chains that stopped earliest are exactly the three with the largest val−test gap.** The finished ResNet-56 seed 2 confirms the pattern: its round 7 failed with only 2.6 pp of damage (accuracy 91.70 against a target of 91.94), while seed 1 at the same round recovered from 1.6 pp and went on to round 8. Every deeper ResNet therefore has one long and one short chain. That ruins the "own fit" for each of them (§4, §5).

### 1.3 t\* is capped at 78

After the probe at t = 66 succeeds, bisection can reach t = 78 at most (resolution 2, and t = 80 is never trained). **21 of the 67 retraining rounds (31%) ended at exactly 78.** For these, the true value is "somewhere in [78, 80)". They are treated as exact, which compresses the high end.

### 1.4 Rounds within a chain are not independent

Each round inherits its parent from the previous one, so p-values computed over rounds overstate the evidence. The stronger evidence is **consistency across seeds**.

### 1.5 `final_sparsity` in `runs_overview.csv` is one round too high for stopped chains

The column takes the maximum over all rounds, including the round that failed. The sparsity actually reached is in the last column of the table in §0.

---

## 2. CE vs KD on ResNet-20

![t* by round](analysis/figures/tstar_by_round.png)

### 2.1 t\*: KD allows a later rewind

The overview reports `mean_d_t_star = +7.74` over 26 paired rounds. That includes rounds 1–3, where neither method needed retraining (Δ = 0 by construction). Restricted to the **16 rounds where both chains retrained and recovered:**

| | Value |
|---|---|
| Mean Δt\* (KD − CE) | **+11.1 epochs** (median +10) |
| KD later / equal / earlier | 13 / 2 / 1 |
| Per seed | +11.8 (n = 5), +11.2 (n = 5), +10.5 (n = 6) |
| Sign test, Wilcoxon | p = 0.002, p = 0.004 (optimistic, see §1.4) |
| Search epochs on these rounds | CE 3,645 → KD 2,799 (−23%) |
| Retraining epochs at t\* | CE 436 → KD 258 (−41%) |

The near-identical effect in all three seeds is convincing on its own. The gap is largest in rounds 5–7 (60–80% sparsity), where KD's t\* is often 15–40 epochs later. Example: seed 3, round 7: CE 32, KD 73.

Over whole chains, the total search cost is less clearly lower (CE 4,093 vs KD 3,649 epochs), because the KD chains in seeds 2 and 3 went one round further.

### 2.2 Capacity: no change

| | KD − CE |
|---|---|
| Val accuracy at t = 2 (full retraining) | **−0.02 pp** |
| Test accuracy of the kept model, paired rounds | +0.05 pp |
| Last round reached | KD deeper in 2 of 3 seeds; mean 85.0% vs 82.9% sparsity |

KD does not raise the best accuracy a pruned ResNet-20 can reach. It gets there with far less retraining. The extra depth reached is weak evidence (one round, 2 of 3 seeds).

### 2.3 Why: κ is halved and almost independent of damage

κ fitted per round (the slope of `ln(err)` against the budget clock, rounds with 3+ trials):

| Round | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|
| CE | 0.0063 | 0.0114 | 0.0129 | 0.0195 | 0.0139 | 0.0303 | 0.0360 |
| KD | 0.0022 | 0.0061 | 0.0071 | 0.0092 | 0.0131 | 0.0131 | 0.0143 |

KD's κ is lower in every round. Under CE, κ grows six-fold from round 3 to round 9; under KD it levels off at about 0.013–0.014.

| Parameter | Variant | CE [95% CI] | KD [95% CI] |
|---|---|---|---|
| `k_damage` | `ln/d_flops/kl` | 0.008 [0.006, 0.012] | **0.002 [0.001, 0.003]** |
| `k_damage` | `pp/d_global/acc` | 0.084 [0.066, 0.111] | **0.026 [−0.013, 0.031]** |
| `k0` | `ln/d_flops/kl` | −0.003 [−0.010, 0.006] | 0.001 [−0.002, 0.007] |
| `c0` | `ln/d_flops/kl` | −0.063 | −0.061 |
| `c_density` | `ln/d_flops/kl` | 0.071 [0.057, 0.130] | 0.064 [0.050, 0.124] |

The capacity terms (c0, c_density) are the same under both losses. The difference is all in κ, mostly in its damage slope. The correlation between per-round κ and `D_kl` falls from 0.53 (CE) to 0.30 (KD).

**Interpretation.** With CE, a heavily damaged network has to rediscover its decision boundaries from hard labels, which needs the high-LR phase, so damage forces an early rewind. With KD, the teacher's soft targets give the student those boundaries directly, so the low-LR epochs are enough even after large damage. The clearest case is seed 3, round 8 under KD: 10.4 pp of damage, and it still recovered with t\* = 50.

**A side effect.** At the same round, KD chain models lose *more* accuracy when pruned (rounds 5+: `D_acc` 3.1 vs 2.0 pp, `D_kl` 0.127 vs 0.077). One plausible reason is that KD parents were rewound later, so they had less high-LR retraining and sit in a sharper region. They recover faster anyway. This is a hypothesis; the data does not test it directly.

### 2.4 Does a2 (c_parent) go to 0 under KD? The data cannot tell

| Variant | CE c_parent [CI] | KD c_parent [CI] |
|---|---|---|
| `pp/d_global/acc` | 0.068 [−0.636, 0.633] | 0.109 [−0.364, 0.618] |
| `ln/d_flops/kl` | −0.161 [−0.753, 0.278] | 0.112 [−0.366, 0.496] |

Both CIs contain 0 under **both** methods, and they are wide. The reason is the design: a parent must have met the target, so its deficit to dense is at most the tolerance.

| Setting | Parent deficit, mean ± SD (pp) | Range |
|---|---|---|
| ResNet-20 | 0.25 ± 0.20 | −0.22 to 0.52 |
| ResNet-32 | 0.18 ± 0.21 | −0.22 to 0.46 |
| ResNet-44 | 0.13 ± 0.22 | −0.26 to 0.42 |
| ResNet-56 | 0.23 ± 0.19 | −0.10 to 0.44 |
| VGG-11 | 0.12 ± 0.16 | −0.12 to 0.40 |

The regressor varies less than the noise in a single val measurement (0.4 pp), so its coefficient is fitted mostly on noise. Testing a2 needs a design that varies the parent deficit on purpose (§8).

---

## 3. Across architectures (KD)

| Model | Rounds with no retraining | Mean κ per round | Probe recovered | Search epochs per seed |
|---|---|---|---|---|
| ResNet-20 | 7 / 28 | 0.0095 | 39% | 1018, 1537, 1460 |
| ResNet-32 | 5 / 16 | 0.0120 | 56% | 411*, 1196 |
| ResNet-44 | 7 / 17 | 0.0112 | 88% | 411*, 738 |
| ResNet-56 | 6 / 16 | 0.0173 | 62% | 893, 530* |
| VGG-11 | **14 / 20** | 0.0093 | 100% | **315, 333** |

\* shortened by the strict target, §1.2.

- **VGG-11 is in a different regime.** With 9.2 M weights for 45 k images, it loses almost nothing until about 80% sparsity. Both chains finished all 10 rounds with about a quarter of ResNet-20's search compute, and its t\* never fell below 67.
- **The deeper ResNets keep t\* at 76–80 for longer**, then fail suddenly with one large jump in damage, rather than declining smoothly as ResNet-20 does.
- **κ has a similar size everywhere** (0.009–0.017). That supports sharing k0 across settings.

### Parameters against structure

![parameters vs descriptors](analysis/figures/params_vs_descriptors.png)

| Model | z_overparam | c0 | c_density | c_parent | k0 | k_damage |
|---|---|---|---|---|---|---|
| ResNet-20 | 1.79 | −0.061 | 0.064 | 0.112 | 0.001 | 0.002 |
| ResNet-32 | 2.33 | −0.068 | 0.033 | 0.455 | 0.006 | 0.002 |
| ResNet-44 | 2.68 | −0.123 | 0.093 | 0.164 | 0.010 | −0.001 |
| ResNet-56 | 2.94 | −0.209 | 0.146 | 0.477 | 0.030 | −0.009 |
| VGG-11 | 5.32 | −0.089 | 0.013 | 1.373 | 0.008 | 0.001 |

- **`c_density` is not a linear function of `z_overparam`.** Among the ResNets it rises with depth (ResNet-32 is the exception, from its short seed-1 chain); VGG-11, much more over-parameterized, has the lowest value. "More over-parameterized means less sensitive to density" holds *between families* but not *within* the ResNets. A straight line through all five points cannot describe both, and §5 shows what that does to the meta-model.
- **VGG-11's `c_parent = 1.37` should not be trusted.** VGG has the fewest trials (30), only 3 retraining rounds per seed, and the smallest spread in parent deficit.
- **ResNet-56's parameters barely moved** when its second chain finished (c_density 0.139 → 0.146, k0 0.031 → 0.030), so they are reasonably stable.

---

## 4. Which formula variant fits best within a setting

`acc_rmse_in_sample` is 0.13–0.28 pp for **every** variant in every setting, below the noise of one val measurement, so in-sample fit cannot separate the variants. The leave-one-run-out t\* error (`loro_MAE`, epochs, all rounds) can:

| Setting | Old `pp/d_global/acc` | Pre-registered `ln/d_flops/kl` | Best variant |
|---|---|---|---|
| ResNet-20 CE | **9.88** | 10.79 | the old one |
| ResNet-20 KD | **6.54** | 7.46 | the old one |
| ResNet-32 KD | 26.50 | **23.07** | any `kl` variant (23.07) |
| ResNet-44 KD | 17.13 | **16.40** | `ln/d_flops/kl` |
| ResNet-56 KD | 12.93 | 11.64 | `ln/d_min/relerr` (6.21) |
| VGG-11 KD | 5.35 | 2.80 | `ln/d_lgeo/kl` (2.70) |

1. **On ResNet-20, the old formula is not beaten.** The differences are about 1 epoch, below the search resolution of 2.
2. **KL damage beats accuracy damage on the over-parameterized VGG-11** (2.7–2.85 for every `kl` variant vs 5.35–5.8). VGG's accuracy drops are often 0 or negative, within noise, while the KL rise still registers damage. For a fixed density measure, `kl` is also the better damage measure on ResNet-32, -44 and -56, by 1–4 epochs.
3. **The density measure hardly matters**, except that `d_min` is best on ResNet-56 and ResNet-20 KD but worst on ResNet-44 and ResNet-20 CE. There is no consistent winner.
4. **The ResNet-32, -44 and -56 scores of 12–28 epochs are artifacts of the data, not of the formula.** Each has one short chain (§1.2). Leaving out the long chain means fitting on 16–18 trials, and that fit predicts far too early a rewind, often "stop". ResNet-56 was at 1.0 epochs before its second chain finished and is at 11.6 now, for this reason.

---

## 5. Transfer to an unseen model (leave one model out)

![transfer](analysis/figures/transfer_kd.png)

### 5.1 Headline numbers with baselines added

The script's MAE includes the 46 rounds where t\* = 80 is known without any model. The table also gives MAE on the **67 rounds that needed retraining**, and baselines that use no formula: predict 80 when no retraining is needed, otherwise a constant learned from the other models.

| Predictor (`ln/d_flops/kl`) | MAE, all rounds | **MAE, retraining rounds** | Signed, retraining rounds |
|---|---|---|---|
| (a) global fit on the other 4 models | **5.54** | **9.86** | +3.7 (slightly too late) |
| (b) parameters from structure | 9.99 | 17.78 | −13.5 (too early) |
| (c) structure + this round's probe κ | 9.24 | 16.44 | −14.7 |
| (d) own fit (leave one seed out) | 11.03 | 19.64 | −11.9 |
| Baseline: mean t\* of the other models | 7.00 | 12.46 | |
| Baseline: median t\* of the other models | 7.08 | 12.60 | |

For the old formula `pp/d_global/acc`, the numbers on retraining rounds are (a) 13.2, (b) 16.5, (c) 13.1, (d) 21.7.

- Only the **global fit** clearly beats the constant baselines, by 2.6 epochs (21%).
- The structure-based predictors (b, c) are **worse than a constant**.
- `ln/d_flops/kl` is the best global fit (9.9 vs 13.2 for the old formula), the one place where the normalized form clearly helps.

### 5.2 `gap_closed_by_b` is misleading

`gap_closed = (a − b) / (a − d)` assumes the own fit (d) is better than the global fit (a). Here d is worse for every variant. For `ln/d_flops/kl`: (5.54 − 9.99) / (5.54 − 11.03) = (−4.45) / (−5.49) = **0.81**. The two negative signs cancel, so "81% of the gap closed" really means "b is 4.5 epochs worse than a". **Ignore this column** until d < a. With two unequal seeds per model, d is not an upper bound: for ResNet-32, -44 and -56 its errors are 36, 31 and 20 epochs (§4, point 4).

### 5.3 Where the meta-model fails: VGG-11

MAE on retraining rounds, by held-out model (`ln/d_flops/kl`):

| Held out | (a) global | (b) structure | (c) structure + probe | (d) own |
|---|---|---|---|---|
| ResNet-20 | 13.2 | 11.7 | 10.8 | 10.2 |
| ResNet-32 | 6.8 | 9.9 | 10.0 | 35.9 |
| ResNet-44 | 8.5 | 6.6 | 7.0 | 30.8 |
| ResNet-56 | 11.8 | 10.2 | **3.4** | 20.4 |
| VGG-11 | **3.2** | **73.8** | **73.8** | 9.3 |

When VGG-11 is held out, the meta-model fits `c_density` as a line over the four ResNets (z_overparam 1.8–2.9, positive slope) and extrapolates it to z = 5.3. The result is a large `c_density`, a capacity term above the threshold, and the prediction "unrecoverable, t = 2" for **every** VGG round, each about 74 epochs wrong. These 6 rounds account for most of (b)'s and (c)'s error. More generally, 18% of all (b) and (c) predictions are exactly t = 2: once predicted capacity crosses the threshold, the prediction falls off a cliff.

### 5.4 Within the ResNet family, structure and the probe help (post hoc)

Scoring only the ResNets as held-out models (retraining rounds):

| Variant | (a) global | (b) structure | (c) structure + probe | (d) own |
|---|---|---|---|---|
| `ln/d_flops/kl` | 10.77 | 10.14 | **8.61** | 21.05 |
| `pp/d_global/acc` | 11.39 | 8.70 | **4.86** | 22.25 |

Within one architecture family, the descriptor-based parameters do a little better than the pooled fit, and the probe helps much more. This is a **post-hoc slice** chosen after seeing the VGG failure. §6 shows that the probe helps just as much without any structure model.

---

## 6. How well can t\* be predicted at all, and does KD help?

The transfer test in §5 asks a narrow question. This section asks the general one: given what is known **before retraining a round**, how close can a prediction of t\* get, which inputs matter, and is t\* easier to predict under KD than under CE?

All predictors below are scored leave one run out on the rounds that needed retraining. A predictor is fitted on every other run and predicts the held-out run's t\*. Every predictor gets the same free check: if the pruned model already meets the target, predict 80. These are additional analyses not in `analyze_kd.py`.

| Predictor | Inputs | Cost before predicting |
|---|---|---|
| Constant | median t\* of the training runs | 0 |
| Round median / round line | the IMP round number | 0 |
| Direct regression | t\* ~ damage + ln(1/density), fitted straight on t\* (`kl` with `d_flops`, or `acc` with `d_global`) | 0 |
| Formula (old / primary) | the full rewind formula, `pp/d_global/acc` or `ln/d_flops/kl` | 0 |
| Probe bracket | only whether the probe at t = 66 recovered; predicts the training runs' median t\* for that outcome | 1 trial (14 epochs) |
| Formula + probe | the formula, with κ taken from this round's probe trial | 1 trial (14 epochs) |

### 6.1 The floor: t\* itself is noisy

How much accuracy changes over the whole rewind range, within each round with 3+ trials:

| Setting | Median accuracy span, earliest → latest rewind | Median gap, t = 2 → best failing trial | Neighbouring trial pairs where the later rewind scored higher | t\* shift from 1 SE of val noise (rough median) |
|---|---|---|---|---|
| ResNet-20 CE | 0.98 pp | 0.58 pp | 24 / 92 (26%) | ~18 epochs |
| ResNet-20 KD | 0.62 pp | 0.38 pp | 19 / 96 (20%) | ~32 epochs |
| ResNet-32 KD | 0.72 pp | 0.68 pp | 8 / 44 | ~14 epochs |
| ResNet-44 KD | 0.60 pp | 0.69 pp | 6 / 34 | ~13 epochs |
| ResNet-56 KD | 0.69 pp | 0.70 pp | 8 / 38 | ~22 epochs |
| VGG-11 KD | 0.63 pp | 0.59 pp | 6 / 24 | ~14 epochs |

(The last column divides the val standard error, in e-folds of error, by each round's fitted κ times the slope of the budget clock at t\*. It is an order-of-magnitude estimate: the clock jumps at the LR drops.)

**Reading:**

- The full accuracy-vs-rewind curve of a round covers only about **1.5–2.5 standard errors** of the validation set. The difference between "recovers" and "doesn't" is often a single standard error.
- Accuracy should fall as t grows, yet **22% of neighbouring pairs go the other way**. That is noise, not a real effect.
- Under KD the curve is **flatter** (0.62 vs 0.98 pp on ResNet-20) because κ is smaller. A flatter curve crosses the target at a less well-defined point, so **each KD t\* measurement is roughly twice as noise-sensitive** as a CE one.

So even a perfect formula would be scored against a target that is itself uncertain by roughly ±10–30 epochs in the middle of the range. MAEs around 5–10 epochs are close to what this setup can show.

### 6.2 Pooled over all KD runs: what predicts t\* best?

Leave one run out over all 11 KD chains (all five models), 50 retraining rounds:

| Predictor | MAE (epochs) | Signed | Too late | Within ±4 epochs |
|---|---|---|---|---|
| Constant | 11.98 | +6.5 | 50% | 20% |
| Round median | 11.26 | +1.9 | 42% | 40% |
| Round line | 11.02 | +0.1 | 44% | 36% |
| Direct regression, acc | 11.04 | −0.7 | 38% | 34% |
| Direct regression, kl | 9.70 | −0.5 | 42% | 38% |
| Formula, old `pp/d_global/acc` | 10.72 | +3.2 | 74% | 46% |
| Formula, primary `ln/d_flops/kl` | **9.16** | +3.1 | 76% | 46% |
| *with the probe (14 epochs spent):* | | | | |
| Probe bracket (no formula) | 6.18 | | | |
| Formula old + probe κ | 6.42 | −0.8 | 62% | 62% |
| **Formula primary + probe κ** | **5.58** | −0.4 | 60% | **64%** |

By held-out model (MAE, epochs):

| Held-out runs of | Constant | Round median | Direct reg. kl | Formula primary | Formula primary + probe |
|---|---|---|---|---|---|
| ResNet-20 | 18.8 | 14.9 | 12.5 | 11.3 | **6.0** |
| ResNet-32 | 9.1 | **3.3** | 4.2 | 6.7 | 6.7 |
| ResNet-44 | 7.2 | **6.5** | 9.2 | 8.9 | 7.4 |
| ResNet-56 | 8.0 | 6.6 | 6.6 | 11.8 | **3.9** |
| VGG-11 | 6.2 | 24.0 | 13.8 | 3.0 | **2.5** |

What this shows:

1. **Without spending any compute, the formula is only a modest improvement.** The primary formula (9.2) beats the constant (12.0) and the round rules (11.0–11.3) by 2–3 epochs. A plain linear regression of t\* on the same two inputs (KL damage and FLOP density) gets 9.7, almost as good. The formula's main advantage is on held-out runs that differ most from the rest (VGG-11, ResNet-20). Its errors lean too late (76% of predictions), which matters in practice (§6.5).
2. **The damage measure is the most useful pre-retraining input.** Swapping accuracy damage for KL damage improves the direct regression from 11.0 to 9.7 and the formula from 10.7 to 9.2.
3. **The probe trial is the single biggest improvement.** It cuts the error from 9.2 to 5.6 and puts 64% of predictions within 4 epochs.
4. **Most of the probe's value does not need the formula.** Predicting from the probe's outcome alone (recovered → t\* in the 66–78 bracket, else the median of earlier t\*) gets 6.2. The formula adds 0.6 epochs on top. Split by the probe's result:

   | Probe at t = 66 | Rounds | Formula primary | Formula primary + probe |
   |---|---|---|---|
   | recovered (t\* ≥ 66) | 32 | 5.2 | 3.3 |
   | failed (t\* < 66) | 18 | 16.1 | 9.7 |

   When the probe recovers, t\* is boxed into a 12-epoch bracket and every method does well. When it fails, t\* can be anywhere from 2 to 64, and even with the probe's κ the error is about 10 epochs. **The hard cases are the low-t\* rounds,** and these are the rounds where retraining is most expensive.
5. **Neither the formula nor the simple rules are best everywhere.** For ResNet-32 and -44, the round median beats every formula. Their t\* stays near 76–80 for most rounds, so "same as usual" is a strong guess. For ResNet-20 and VGG-11, the round median is poor (15, 24) because their t\* trajectories differ from the other models.

### 6.3 Is t\* easier to predict under KD than under CE?

Same setting (ResNet-20), same three seeds, leave one run out within each method (CE 17 rounds, KD 19 rounds):

| Predictor | CE MAE | KD MAE | Better under |
|---|---|---|---|
| Constant | 17.9 | 18.3 | tie |
| Round median | **9.4** | 13.9 | CE |
| Round line | 11.5 | 9.0 | KD |
| Direct regression, kl | 12.2 | 11.4 | tie |
| Formula, old | 13.9 | **9.0** | KD |
| Formula, primary | 15.2 | 10.2 | KD |
| Probe bracket | **7.1** | 9.9 | CE |
| Formula old + probe κ | 7.7 | 8.0 | tie |
| Formula primary + probe κ | 8.4 | 8.1 | tie |

Per held-out seed (formula old / formula old + probe): CE 15.2, 10.6, 15.5 / 4.3, 5.4, 12.8; KD 12.8, 3.7, 11.4 / 5.2, 5.1, 12.9. Seed 3 is the hardest for every predictor under both methods.

**The answer is no, not overall:**

- **The formula fits KD better.** Without the probe, its error drops from 13.9 to 9.0. Under KD, κ hardly depends on damage (§2.3), so the formula's two-part κ is closer to the truth. Under CE, κ grows steeply with damage and sparsity, so a misjudged damage value moves the prediction more.
- **The simplest rule does the opposite.** The round median is better under CE (9.4 vs 13.9). CE t\* falls along a fairly regular path by round, while KD t\* stays high and then drops at a round that varies by seed (seed-to-seed SD of t\* in rounds 7–8: CE 1–6 epochs, KD 13–16).
- **With the probe, the two methods converge** (7.7–8.4 vs 8.0–8.1). Once κ is measured directly, it no longer matters that KD's κ is easier to model.
- **The noise floor works against KD.** Its flatter curves make each t\* about twice as sensitive to val noise (§6.1). Some of KD's advantage in the formula is spent on measurement noise.

With 17–19 rounds per method from three seeds, differences under about 3 epochs are within the seed-to-seed spread. The robust conclusions are only the ones that hold in all three seeds: the formula fits KD better than CE without the probe, and the probe helps both.

**Comparison with the earlier CE experiments.** In Part 3 ([formula_eval/report.md](../data_order_experiments/formula_eval/report.md)), the revised formula reached 7.3 epochs on retraining rounds for ResNet-20 (leave one run out over 20 runs), and the round median trained on the same α reached 6.5. With only 3 runs per method here, the same kinds of predictor reach 9–14 epochs. That fits the general picture: with enough runs from the *same* setting, simple round-based rules are hard to beat. The formula earns its place when the setting changes (new α, new model) and those rules break.

### 6.4 Do structure descriptors improve prediction in general?

Not on this evidence. The pooled leave-one-run-out formula (§6.2), which uses no structure model, gets 9.2 (5.6 with the probe). The structure meta-model in §5 gets 17.8 (16.4) for unseen models, and 10.1 (8.6) on ResNets only. Structure only helps when the new model sits inside the range of the training models, and even then the probe helps more.

### 6.5 Using a prediction instead of the search

The primary formula with the probe is too late in 60% of rounds, although mostly by a few epochs. A prediction that is too late means a failed retraining run. Subtracting a safety margin m from the prediction trades extra retraining epochs for fewer failures (pooled KD, 50 rounds):

| Predictor | Margin | MAE | Too late | Mean retraining epochs (optimum: 14) |
|---|---|---|---|---|
| Formula primary + probe | 0 | 5.6 | 60% | 14 |
| | **4** | 7.0 | **16%** | 18 |
| | 8 | 9.9 | 10% | 22 |
| Formula primary | 4 | 9.1 | 36% | 15 |
| | 8 | 10.3 | 30% | 19 |
| Direct regression, kl | 8 | 13.3 | 20% | 23 |

**A rough compute comparison:** the search in these experiments cost **164 epochs per retraining round** on average (5.7 trials). The probe plus a single retrain at the predicted t\* with a 4-epoch margin costs about 14 + 18 = 32 epochs, and fails in 16% of rounds. Even if every failure costs another full 78-epoch run, the expected cost is about 45 epochs, **roughly a quarter of the search**, at the price of rewinding on average 4 epochs earlier than necessary. Without the probe, the 30–36% failure rate erases most of the saving. This is the most practical result of the prediction analysis.

### 6.6 Answer

| Question | Answer |
|---|---|
| Can t\* be predicted well before any retraining? | Moderately: about 9 epochs MAE, 2–3 epochs better than a constant or round rule. The KL damage measure carries most of the information. |
| What predicts t\* best? | One probe trial at t = 66 plus the formula: 5.6 epochs MAE, 64% within 4 epochs. The probe's outcome alone gets 6.2. |
| Does KD make t\* more predictable? | Only for the formula without the probe (13.9 → 9.0 on ResNet-20). Simple rules do worse under KD, and with the probe both methods reach about 8. KD's flatter curves make t\* noisier to measure. |
| What limits all of this? | Measurement noise. The whole accuracy curve of a round covers about 2 val standard errors, so t\* is uncertain by roughly 10–30 epochs in the middle of the range. |
| Is it useful anyway? | Yes. Probe + formula with a 4-epoch margin would cost about a quarter of the binary search, failing in 16% of rounds. |

---

## 7. Conclusions

| Question | Answer from this data | Confidence |
|---|---|---|
| Does KD change t\*? | Yes: about 11 epochs later on ResNet-20, consistent across 3 seeds | High |
| Does KD change capacity? | No (−0.02 pp) | High |
| Which formula terms change under KD? | κ (halved), especially `k_damage` (about ¼). c0 and c_density do not change. | High |
| Does a2 (c_parent) drop to 0 under KD? | Can't tell: it is ~0 under CE too, and the design can't measure it | n/a; needs a new design |
| Is t\* more predictable under KD? | Not overall; see §6.3 | Medium |
| How well can t\* be predicted? | ~9 epochs before retraining, ~5.6 with one probe trial | Medium (noise-limited) |
| `ln` form vs old `pp` form | Same within a setting; `ln/d_flops/kl` is better pooled and across models | Medium |
| KL vs accuracy as the damage measure | KL is better, clearly so for over-parameterized models | Medium |
| Can parameters be predicted from structure? | Not across families (fails on VGG). Slightly within ResNets; the probe helps more. | Low |

---

## 8. Recommended next steps

In order of value per GPU hour:

1. **Make the target, and therefore t\*, less noisy.** This is now the main limit on every result. Options, all needing a fresh `runs_dir`:
   - Set the target from the dense model's val accuracy averaged over epochs 75–80 (LR 0.001, weights barely moving) rather than from epoch 80 alone. This stops chains like ResNet-32 seed 1 and ResNet-56 seed 2 from ending early by chance.
   - Use a larger validation split (e.g. 10k: the SE drops from 0.40 to 0.28 pp), or decide recovery on val loss or KL to the teacher, which are much less noisy than accuracy.
   - Loosen `rel_tol` (e.g. 0.08), so the target sits further from the noise.
2. **Make the probe part of the method.** §6.5 suggests "probe at 66, then one retrain at the formula's t\* minus 4 epochs" as a cheap replacement for the binary search. Test it directly on a fresh seed: run the rule, then confirm with the search.
3. **Add a third seed for ResNet-32, -44 and -56**, so each model has a usable own fit and (d) becomes a real upper bound.
4. **Fix the analysis script:**
   - Report MAE on retraining rounds and the constant and round-median baselines next to every predictor in `summary.md`.
   - Report `gap_closed` only when `d_own_fit < a_global`; otherwise show "n/a".
   - Make `final_sparsity` the sparsity of the last *recovered* round.
   - Treat t\* = 78 as censored (≥ 78), e.g. with a Tobit-style fit.
5. **Stop the meta-model from extrapolating.** Clamp each predicted parameter to the range seen in training, or fall back to the global fit when the descriptor lies outside it. Models between z ≈ 3 and 5.3 (wide ResNets, VGG-13/16) would show whether `c_density` vs over-parameterization is really nonlinear.
6. **To test a2,** vary the parent deficit on purpose: in some rounds continue from a parent that *misses* the target by 0.5–2 pp (a failed trial between t_min and t\*).
7. **Report the KD result as the main finding:** retraining compute 23–41% lower at equal accuracy, explained by κ being halved and losing its dependence on damage. It holds in every seed and does not depend on the prediction or transfer questions.
