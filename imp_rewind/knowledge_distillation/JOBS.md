# The KD experiment jobs: what each one does and why

[`run_all.py`](run_all.py) turns [`plan.json`](plan.json) into **26 jobs** and runs them one after another. Each job is a separate call to [`kd_job.py`](kd_job.py) and writes its own log, `runs/logs/<job>.log`. This page explains each kind of job, why it exists, and what every job in this run produced.

For setup and how to run, see [README.md](README.md). For what the results mean, see [KD_RESULTS_ANALYSIS.md](KD_RESULTS_ANALYSIS.md).

---

## 1. The three kinds of job

### `prepare:<dataset>`: check the data (1 job)

```
python kd_job.py prepare --dataset cifar10
```

**What it does.** Loads CIFAR-10 from `../data/cifar-10-batches-py/` and prints the shapes and class count. It does not train anything.

**Why.** It fails within seconds if the data is missing or broken, so the error doesn't surface hours later inside a GPU job. It is marked `always`, so it runs again every time `run_all.py` starts (this is why `status.json` shows 5 attempts: one per restart, not five failures).

### `dense:<setting>:seed<k>`: train the teacher (11 jobs)

```
python kd_job.py dense --dataset cifar10 --model resnet20 --seed 1
```

**What it does.**
1. Trains the full, unpruned model for T = 80 epochs: SGD, LR 0.1 (0.05 for VGG-11), divided by 10 at epochs 40 and 60, on the 45k-image training split.
2. Saves a checkpoint after **every** epoch (`dense/checkpoints/epoch_000..080.pt`).
3. Writes `final_metrics.json` (val and test accuracy) and `descriptors.json` (weight count, depth, conv MACs, teacher entropy and the three meta-model descriptors `z_overparam`, `z_difficulty`, `z_log_depth`).

**Why each output is needed.**

| Output | Used for |
|---|---|
| 81 epoch checkpoints | Rewinding. A trial at rewind epoch t starts from `epoch_t.pt`. Without every epoch, the t\* search can't test arbitrary t. |
| Final model (epoch 80) | The **KD teacher** for every round of the `kd` chains, and the reference for every KL measurement. |
| Dense val accuracy | Sets the recovery target: `err ≤ err_dense × 1.055`. |
| `descriptors.json` | The structure features that the transfer test uses to predict the formula's parameters for an unseen model. |

Each seed has its own dense model, so seeds differ in initialization, data order and teacher.

### `imp:<setting>:seed<k>:<method>`: one IMP chain with t\* search (14 jobs)

```
python kd_job.py imp --dataset cifar10 --model resnet20 --seed 1 --method kd
```

**What it does, every round (up to 10):**

| Step | What happens | Why |
|---|---|---|
| 1. Prune | Removes 20% of the remaining conv weights by global magnitude. | Standard IMP. Density goes 0.80, 0.64, 0.51 … 0.107 over 10 rounds. |
| 2. BN recalibration | Re-estimates BatchNorm statistics on 100 training batches. | Pruning shifts the activation statistics. Without recalibration, the measured damage would mostly be BN mismatch. |
| 3. Measure, before any retraining | Accuracy drop `D_acc`, rise in KL to the dense teacher `D_kl`, relative error rise `D_relerr`, four densities (`d_global`, `d_flops`, `d_min`, `d_lgeo`), per-layer densities. | These are the formula's inputs. They must be cheap and known **before** retraining, or the formula can't save any compute. |
| 4. Skip check | If the pruned model already meets the target, t\* = 80 and no retraining is done. | Early rounds often lose nothing. |
| 5. t\* search | Trial at t = 2 (t_min) → probe at t = 66 → bisection to a resolution of 2 epochs. Each trial rewinds to dense epoch t, applies the mask and retrains to epoch 80. | t\* is "the latest rewind that still recovers", i.e. the cheapest retraining that works. The t = 2 trial measures the **capacity** (best accuracy reachable at this density). The probe gives one late point on the accuracy-vs-budget curve in every round, which is what κ is fitted from. |
| 6. Continue or stop | The best recovering trial becomes the parent of the next round. If even t = 2 fails, the chain stops (`stopped_unrecoverable`). | The parent is a model that meets the target, so every round starts from a "recovered" network. |

**The retraining loss (`--method`) is the only thing that differs between the paired chains:**

| Method | Loss | Why it is in the plan |
|---|---|---|
| `ce` | Cross-entropy | Control. Same protocol as the earlier rewind experiments. |
| `kd` | `0.1·CE + 0.9·T²·KL(teacher‖student)`, T = 4, teacher = dense epoch 80 | The question being tested: does learning from the dense model change how fast a pruned net recovers, and the formula's parameters? |

CE and KD trials use the same random data order (`seed·100000 + round·1000 + t`), so where the two chains reach the same round with the same mask, the comparison is paired.

**Outputs:** `rounds.csv` (one row per round), `rewind_trials.csv` (one row per trial), `round_XX/` (summary, per-layer density, trial JSONs and per-epoch curves), `masks/`, `DONE.json`.

---

## 2. Why the plan is staged this way

| Stage | Jobs | Purpose |
|---|---|---|
| `step1_kd_vs_ce_resnet20` | 3 dense + 6 IMP (ResNet-20, seeds 1–3, `kd` and `ce`) | **Isolate the effect of KD.** Same architecture, same teacher, same data order; only the loss differs. Three seeds give run-bootstrap CIs on the parameters. |
| `step3_models_seed1` | 4 dense + 4 IMP (ResNet-32, ResNet-44, VGG-11, ResNet-56; `kd`) | **Settings for the transfer test.** The ResNets vary depth only (0.27M → 0.85M weights). VGG-11 is a different family: 9.2M weights, 8 conv layers, no skip connections. |
| `step3_models_seed2` | 4 dense + 4 IMP (same models, seed 2) | **A second seed per model**, so each model has a leave-one-run-out "own fit" and a rough CI. |

Models run from cheapest to most expensive so that a first transfer result is available early. Only `kd` runs on the new models, because the transfer test is about the KD formula.

---

## 3. Every job in this run

Times are wall-clock minutes from `runs/status.json`, summed over all attempts. "Last OK" is the last round that recovered. A chain's reported `final_sparsity` in `analysis/runs_overview.csv` is one round higher than this when the chain stopped, because it counts the round that failed.

### Prepare and dense

| # | Job | Minutes | Dense val / test acc | Notes |
|---|---|---|---|---|
| 1 | `prepare:cifar10` | 0.1 | n/a | Reruns on every start |
| 2 | `dense:cifar10_resnet20:seed1` | 38 | 90.78 / 90.24 | |
| 5 | `dense:cifar10_resnet20:seed2` | 40 | 91.08 / 90.67 | |
| 8 | `dense:cifar10_resnet20:seed3` | 40 | 90.52 / 90.27 | |
| 11 | `dense:cifar10_resnet32:seed1` | 62 | **92.58** / 91.29 | Val 1.3 pp above test (a lucky val draw); makes this chain's target unusually strict |
| 13 | `dense:cifar10_resnet44:seed1` | 48 | 92.16 / 91.30 | 4 attempts: CUDA "unknown error" crashes and a Windows process kill (exit 1073807364); resumed each time |
| 15 | `dense:cifar10_vgg11:seed1` | 19 | 90.70 / 90.21 | LR 0.05 |
| 17 | `dense:cifar10_resnet56:seed1` | 50 | 92.00 / 91.37 | |
| 19 | `dense:cifar10_resnet32:seed2` | 30 | 91.36 / 91.16 | |
| 21 | `dense:cifar10_resnet44:seed2` | 15 | 91.86 / 91.45 | |
| 23 | `dense:cifar10_vgg11:seed2` | 7 | 91.00 / 90.50 | |
| 25 | `dense:cifar10_resnet56:seed2` | 19 | **92.36** / 91.41 | Val 0.95 pp above test; this chain stopped early too |

### IMP chains

| # | Job | Minutes | Status | Last OK round (sparsity) | Trials | Search epochs | Notes |
|---|---|---|---|---|---|---|---|
| 3 | `imp:…resnet20:seed1:kd` | 579 | stopped at round 8 | 7 (79.0%) | 32 | 1018 | |
| 4 | `imp:…resnet20:seed1:ce` | 756 | stopped at round 9 | 8 (83.2%) | 41 | 1559 | |
| 6 | `imp:…resnet20:seed2:kd` | 1867 | stopped at round 10 | 9 (86.6%) | 44 | 1537 | First attempt crashed after 21 h (CUDA illegal memory access); about 1,277 min lost before the resume |
| 7 | `imp:…resnet20:seed2:ce` | 566 | stopped at round 8 | 7 (79.0%) | 32 | 1160 | |
| 9 | `imp:…resnet20:seed3:kd` | 881 | **completed** | 10 (89.3%) | 41 | 1460 | Only ResNet chain to finish all 10 rounds |
| 10 | `imp:…resnet20:seed3:ce` | 676 | stopped at round 10 | 9 (86.6%) | 39 | 1452 | |
| 12 | `imp:…resnet32:seed1:kd` | 406 | stopped at round 6 | 5 (67.2%) | 16 | 411 | Short because of the strict target (see dense job 11) |
| 14 | `imp:…resnet44:seed1:kd` | 253 | stopped at round 7 | 6 (73.8%) | 16 | 411 | Short; dense val also 0.9 pp above test |
| 16 | `imp:…vgg11:seed1:kd` | 92 | **completed** | 10 (89.3%) | 15 | 315 | 7 of 10 rounds needed no retraining |
| 18 | `imp:…resnet56:seed1:kd` | 701 | stopped at round 9 | 8 (83.2%) | 30 | 893 | |
| 20 | `imp:…resnet32:seed2:kd` | 440 | stopped at round 10 | 9 (86.6%) | 39 | 1196 | |
| 22 | `imp:…resnet44:seed2:kd` | 161 | stopped at round 10 | 9 (86.6%) | 28 | 738 | |
| 24 | `imp:…vgg11:seed2:kd` | 36 | **completed** | 10 (89.3%) | 15 | 333 | 7 of 10 rounds needed no retraining |
| 26 | `imp:…resnet56:seed2:kd` | 51 in the final session (earlier sessions not recorded) | stopped at round 7 | 6 (73.8%) | 18 | 530 | Crashed on resume (`RNG state must be a torch.ByteTensor`), fixed in `a1a8b1d`, finished in `eec9a61`. Dense val also 0.95 pp above test |

**All 26 jobs have finished** (commit `eec9a61`). Running `python run_all.py` again skips every job and only refreshes the analysis.

---

## 4. Analysis (not a job)

After every finished IMP chain, `run_all.py` runs [`analyze_kd.py`](analyze_kd.py), which reads `runs/` and rewrites `analysis/`. It needs no GPU and can be run at any time:

```bash
python analyze_kd.py --runs_dir runs --out analysis
```
