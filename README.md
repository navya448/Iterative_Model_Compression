# Iterative Model Compression

B.Tech major project (Computer Science and Engineering, Shiv Nadar Institution of Eminence) by Navya Jain, Krishna Agarwal and Anushi Gupta, supervised by Dr. Snehasis Mukherjee.

The project studies **iterative magnitude pruning (IMP) with weight rewinding** on CIFAR-10. The main question: after each pruning round, **how late can the pruned network be rewound and still recover dense accuracy**, and can that point (t\*) be predicted before any retraining? Knowing t\* in advance would remove most of IMP's retraining cost.

The work is organised as four experiments, plus one side experiment:

| | Experiment | Folder | Model |
| --- | --- | --- | --- |
| A | Dense baselines and the learning-rate schedule | [`base_model_eval/`](base_model_eval/) | ResNet-56 |
| B | One-step global magnitude pruning with fine-tuning | [`imp_finetuning/`](imp_finetuning/), [`iterative_magnitude_pruning/`](iterative_magnitude_pruning/) | ResNet-18 |
| C | IMP with weight rewinding: measuring and predicting t\* | [`imp_rewind/`](imp_rewind/) | ResNet-20 |
| D | Knowledge distillation across architectures | [`imp_rewind/knowledge_distillation/`](imp_rewind/knowledge_distillation/) | ResNet-20/32/44/56, VGG-11 |
| – | IMP with dynamic-LR retraining instead of rewinding | [`dynamic lr/`](dynamic%20lr/) | ResNet-20 |

The full write-up is in [`final_report/main.tex`](final_report/main.tex) (an Overleaf export is in `final_report/final_report_overleaf.zip`).

## Key findings

1. **The learning-rate schedule decides convergence.** ResNet-56 reached 93.79% val accuracy with step decay and only 88.69% with a constant LR, which never settled.
2. **One-step pruning reaches its limit quickly.** Fine-tuning recovers ResNet-18 to within 0.35 pp of dense even at 90% sparsity, but the damage before fine-tuning grows sharply past 60%, which favours gradual pruning.
3. **Late rewinds are usually enough.** In IMP on ResNet-20, most rounds up to about 80% sparsity recover from a late rewind that replays only a small share of the learning-rate budget.
4. **Sparsity is the dominant signal.** A straight line on sparsity predicts t\* at least as well as rules based on pruning damage. A learning-rate-budget formula is safer (fewer too-late guesses) but not more accurate.
5. **Much of the run-to-run spread in t\* is retraining noise.** Changing only the training data order already produces a visible spread, which limits how precisely any rule can predict t\*.
6. **A conservative sparsity formula is a practical rule.** Three interpretable parameters (a knee at ~55% sparsity, a collapse point at ~91.5%, and a steepness), plus a 5-epoch safety margin, keep every measured t\* above the prediction:
   `t̂ = min(80, 90.6 + 15.7·ln(0.915 − s))`
7. **Knowledge distillation makes retraining cheaper, not the pruned network better.** On ResNet-20, KD allows a rewind about 11 epochs later (consistent across 3 seeds), with 23–41% less retraining and unchanged accuracy. See [`KD_RESULTS_ANALYSIS.md`](imp_rewind/knowledge_distillation/KD_RESULTS_ANALYSIS.md).

## Project structure

```text
data-/cifar-10-batches-py/        CIFAR-10 (python version) for Experiments A and B

base_model_eval/                  Experiment A: dense ResNet-56 baselines
  base_model_eval.py                MultiStepLR decay run
  base_model_eval_no_lr_decay.py    Constant LR 0.1 run
  batchwise_grad_weight_norm_analysis.py   Per-batch gradient/weight norm analysis
  plot_no_lr_decay_metrics.py, plot_lr_comparison.py
  *_training_metrics.csv, output_*.txt, plots*/

imp_finetuning/                   Experiment B: one-step pruning + fine-tuning
  imp_finetuning.py
  magnitude_pruning_results.csv, magPruning.txt

iterative_magnitude_pruning/      Experiment B config and ResNet-18 dense baseline metrics

imp_rewind/                       Experiment C: IMP with rewinding (see its README)
  common.py, rules.py               Shared training/pruning code; candidate t* rules
  train_dense.py, run_imp.py        Dense run; IMP rounds with binary search for t*
  analyze.py                        Rule scores, feature correlations, figures
  runs/, analysis/                  First two seeds
  repeated_experiments/             10 independent seeds
  data_order_experiments/           1 init, 10 data orders; formula_eval/ has the revised formula
  knowledge_distillation/           Experiment D (see its README)
  data/cifar-10-batches-py/         CIFAR-10 copy used by imp_rewind and dynamic lr

dynamic lr/                       IMP with a plateau-based LR controller, no rewinding
  exp_01.py

final_report/                     LaTeX report and figures
```

Checkpoints (`*.pt`, `*.pth`) are not tracked by Git; see [`.gitignore`](.gitignore).

## Setup

```powershell
# CUDA build of PyTorch; pick the cuXXX matching your driver (https://pytorch.org/get-started/locally/)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy pandas matplotlib scipy
```

- Experiments A and B read CIFAR-10 from `data-/cifar-10-batches-py/` and do not download it.
- `imp_rewind/` and `dynamic lr/` use `imp_rewind/data/` (torchvision downloads it there if missing; the KD scripts never download).
- A CUDA GPU is used automatically when available. The IMP experiments are impractical on CPU.

> **Windows note:** if a run ends with `OMP: Error #15: Initializing libiomp5md.dll`, more than one OpenMP runtime is loaded (typically from mixing conda and pip packages). Setting `$env:KMP_DUPLICATE_LIB_OK="TRUE"` is a common workaround; the proper fix is to install PyTorch and NumPy from a single package source.

---

## Experiment A: dense baselines (`base_model_eval/`)

CIFAR-10 ResNet-56 (three stages of 9 basic blocks, 16/32/64 channels).

| Setting | Value |
| --- | --- |
| Epochs | 200 |
| Batch size | 128 |
| Optimizer | SGD, lr 0.1, momentum 0.9, weight decay 1e-4 |
| LR schedule | MultiStepLR, ×0.1 at epochs 150 and 175 (or constant 0.1 for the ablation) |
| Augmentation | Random crop (padding 4), random horizontal flip |

Each epoch records train/val loss and accuracy, gradient norm, weight norm and weight change from the previous epoch.

```powershell
python base_model_eval/base_model_eval.py               # LR decay; writes checkpoints/
python base_model_eval/base_model_eval_no_lr_decay.py   # constant LR
python base_model_eval/plot_no_lr_decay_metrics.py
python base_model_eval/plot_lr_comparison.py
python base_model_eval/batchwise_grad_weight_norm_analysis.py [--checkpoint PATH] [--max-batches N]
```

The batchwise analysis loads a trained checkpoint (default `checkpoints/resnet56_cifar10_final.pth`) and records per-mini-batch loss and global/per-layer gradient and weight norms over one pass of the training set.

| Run (epoch 200) | Train acc. | Val acc. | Val loss | Weight norm |
| --- | --- | --- | --- | --- |
| MultiStepLR (0.1 → 0.01 → 0.001) | 99.92% | **93.79%** | 0.268 | 66.15 |
| Constant LR 0.1 | 95.17% | 88.69% | 0.413 | 73.78 |

With a constant LR, epoch-to-epoch weight change is still about 13.9 at epoch 200, against 0.06 with decay.

## Experiment B: one-step pruning with fine-tuning (`imp_finetuning/`)

The dense model is pruned once with global unstructured magnitude pruning to 20/40/60/80/90% sparsity, then fine-tuned for 50 epochs with the mask fixed.

```powershell
python imp_finetuning/imp_finetuning.py
```

Recorded results (ResNet-18, 11.16M prunable parameters):

| Sparsity | Non-zero params | Acc. before FT | Acc. after FT | Recovered (pp) |
| --- | --- | --- | --- | --- |
| 0% (dense) | 11,164,352 | 95.18% | 95.18% | – |
| 20% | 8,931,482 | 95.21% | 95.38% | +0.17 |
| 40% | 6,698,612 | 95.21% | 95.36% | +0.15 |
| 60% | 4,465,741 | 94.97% | 95.32% | +0.35 |
| 80% | 2,232,871 | 89.66% | 95.06% | +5.40 |
| 90% | 1,116,436 | 42.35% | 94.83% | +52.48 |

> The script currently loads the ResNet-56 checkpoint from Experiment A; the table above is from the earlier ResNet-18 run (config in `iterative_magnitude_pruning/experiment_config.json`).

## Experiment C: IMP with weight rewinding (`imp_rewind/`)

Full instructions: [`imp_rewind/README.md`](imp_rewind/README.md).

**Setup.** ResNet-20 on CIFAR-10, 45k train / 5k val / 10k test, T = 80 epochs, SGD 0.1 (÷10 at epochs 40 and 60). Each round prunes 20% of the remaining conv weights by global magnitude (sparsity after round k is 1 − 0.8^k), for 10 rounds. A round "recovers" when final val accuracy ≥ dense val accuracy − α. For each round, a binary search over rewind epochs finds t\*, the latest rewind that still recovers. Every candidate rule's prediction is recorded before the search, so it can't be tuned to the answer.

```bash
cd imp_rewind
python train_dense.py --seed 1 --run_dir runs/seed1
python run_imp.py     --seed 1 --run_dir runs/seed1
python analyze.py     --runs runs/seed1 runs/seed2 --out analysis
```

The work proceeded in steps, each in its own folder:

| Step | Folder | What it does |
| --- | --- | --- |
| 1–2 | `runs/`, `analysis/` | Measure t\* on two seeds; build candidate rules (damage matching, sparsity line, learning-rate-budget formula) |
| 3 | [`repeated_experiments/`](imp_rewind/repeated_experiments/README.md) | Test the rules on held-out runs from a 10-seed experiment (α = 0.5 pp) |
| 4 | [`data_order_experiments/`](imp_rewind/data_order_experiments/README.md) | Same init, 10 data orders (α = 2.5 pp) to isolate retraining noise; [`formula_eval/`](imp_rewind/data_order_experiments/formula_eval/report.md) fits a revised formula |
| 5 | final report | Sparsity-based lower-bound formula for t\* with a safety margin |

**Held-out comparison (10 seeds).** Simple rules (sparsity line + check, round median + check) have the lowest t\* error, about 7 epochs. The learning-rate formula is at about 8–9 epochs but, with a 0.1 pp margin, is too late in only ~23% of rounds and saves ~20% of retraining relative to always rewinding to t_min. Damage-matching rules are off by 12–14 epochs.

**Revised formula (leave-one-run-out over all 20 runs).** Adding the parent model's deficit and the pruning damage to the formula cuts t\* MAE from 8.28 to 5.28 epochs (α = 0.5) and from 4.77 to 2.93 (α = 2.5).

## Experiment D: knowledge distillation (`imp_rewind/knowledge_distillation/`)

Full instructions: [`README.md`](imp_rewind/knowledge_distillation/README.md), job list: [`JOBS.md`](imp_rewind/knowledge_distillation/JOBS.md), results: [`KD_RESULTS_ANALYSIS.md`](imp_rewind/knowledge_distillation/KD_RESULTS_ANALYSIS.md).

The dense model is the teacher and each pruned model is retrained as the student (`0.1·CE + 0.9·T²·KL`, T = 4). The plan compares KD with plain CE on ResNet-20 (3 seeds) and runs KD on ResNet-32/44/56 and VGG-11 (2 seeds each), to test whether the rewind formula's parameters can be predicted from architecture.

```bash
cd imp_rewind/knowledge_distillation
python run_all.py --smoke   # quick end-to-end check
python run_all.py           # full plan, resumable
```

Results so far (14 chains, 122 rounds, 398 rewind trials):

- KD allows a later rewind in 13 of 16 paired ResNet-20 rounds, about +11 epochs, by halving κ (how fast accuracy falls as the rewind moves later). Capacity is unchanged.
- A single pooled fit (`ln/d_flops/kl`) is the best predictor for an unseen model (9.8 epochs MAE vs ~12 for a constant guess). Predicting parameters from structure fails on VGG-11 but may work within the ResNet family.

## Side experiment: dynamic-LR retraining (`dynamic lr/`)

Tests whether IMP can recover accuracy **without rewinding**: after each pruning round, training continues from the pruned weights, and a controller lowers the LR only when validation loss and accuracy plateau. Same ResNet-20 / CIFAR-10 setup as Experiment C, for direct comparison. See [`dynamic lr/README.md`](dynamic%20lr/README.md).

```powershell
cd "dynamic lr"
python exp_01.py --seed 99 --dense_epochs 2 --rounds 2 --max_epochs 4 --run_dir runs\smoke   # smoke test
python exp_01.py --seed 1                                                                     # full run
```

## Limitations

- All t\* results are for CIFAR-10 with one 80-epoch step schedule; the KD study adds architectures but not datasets.
- t\* is measured noisily: one retrain per trial, a 5,000-image validation set, and 2-epoch search resolution.
- The sparsity formula was fitted in-sample on the data-order runs at a single tolerance and has not yet been tested in a closed loop.
- Unstructured sparsity reduces parameter count but gives no speed-up without sparse kernels.
