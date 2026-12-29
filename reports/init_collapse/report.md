# Rank collapse at initialization

**Question.** How often are the node embeddings already collapsed before the first optimizer step, and does that stop a model from interpolating its training data?

**Answer.**

1. **Without BatchNorm, collapse at initialization is common and increases with depth.** At depth 64, 75% of runs on Amazon-ratings, 83% on ogbn-arxiv and 80% on Peptides-func start with an effective rank of at most 3 (non-finite runs excluded).
2. **With BatchNorm in train mode, no run starts collapsed.** This holds for all 1,133 BatchNorm runs. The lowest effective rank is 13.
3. **Plain residual connections do not prevent collapse.** On Amazon-ratings and ogbn-arxiv they collapse more often than no strategy at all. GraphCON is the most resistant strategy without BatchNorm.
4. **Collapse at initialization does not rule out interpolation.** On ogbn-arxiv, 16 runs that start collapsed, all residual GCN or GAT without BatchNorm, reach at least 99% training accuracy. On the other two datasets no such run does.

## Setup

Each of the 2,104 training runs (width 128, dropout 0, He initialization, seeds 42-44, depths 2-64) was rebuilt from its configuration and seed. The metrics were computed on the final node embeddings, on the validation data, before any optimizer step.

- **Collapsed:** effective rank <= 3. The effective rank is the exponential of the entropy of the normalized singular values, so its maximum here is 128.
- **Interpolating:** final `train_acc` >= 0.99.
- **Non-finite:** embeddings containing NaN or infinity. These are left out of all rates and averages, and counted separately.
- **Eval mode** uses BatchNorm's untrained running statistics (mean 0, variance 1). **Train mode** normalizes with batch statistics, as in the first training step.

**The mode only matters with BatchNorm, and there it decides the result.** In eval mode an untrained BatchNorm layer does almost nothing: the rank differs from the same model without BatchNorm by at most 7%, and typically by less than 0.1%. Eval mode therefore describes the architecture without normalization. Train mode describes what the optimizer starts from.

## Results per dataset

| | Amazon-ratings | ogbn-arxiv | Peptides-func |
|---|---|---|---|
| Runs | 702 | 700 | 702 |
| **Eval mode** | | | |
| Collapse rate | 22.9% (152/663) | 33.4% (208/622) | 54.6% (383/702) |
| Collapse rate, interpolating runs | 20.9% (23/110) | 37.8% (62/164) | 31.3% (15/48) |
| Mean effective rank | 27.8 | 13.7 | 3.4 |
| Non-finite runs | 39 | 78 | 0 |
| **Train mode** | | | |
| Collapse rate | 10.4% (71/684) | 14.8% (98/664) | 21.9% (154/702) |
| Collapse rate, interpolating runs | 0% (0/116) | 8.9% (16/179) | 0% (0/48) |
| Mean effective rank | 64.0 | 54.8 | 42.3 |
| Non-finite runs | 18 | 36 | 0 |

![Eval mode](init_collapse_eval.png)

*Eval mode. Top: collapse rate; pink numbers are finite interpolating runs. Bottom: median effective rank with 25-75% band; the dotted line is the threshold of 3. The green line jumps because that group mixes residual models (low rank) with U-Net and GraphCON (high rank).*

![Train mode](init_collapse_train.png)

*Train mode. All remaining collapse comes from runs without BatchNorm.*

## Depth

Collapse rate of runs **without BatchNorm** (eval mode), as collapsed/finite runs:

| Depth | Amazon-ratings | ogbn-arxiv | Peptides-func |
|---|---|---|---|
| 2 | 0% (0/54) | 0% (0/54) | 19% (10/54) |
| 4 | 0% (0/54) | 9% (5/54) | 39% (21/54) |
| 8 | 0% (0/54) | 28% (15/54) | 57% (31/54) |
| 16 | 35% (19/54) | 50% (27/54) | 74% (40/54) |
| 32 | 50% (27/54) | 69% (24/35) | 80% (43/54) |
| 64 | 75% (27/36) | 83% (30/36) | 80% (43/54) |
| All | 24% (73/306) | 35% (101/287) | 58% (188/324) |

Peptides-func starts from a low rank even in shallow models: the median at depth 2 without any strategy is 3.5, against 50 on Amazon-ratings and 21 on ogbn-arxiv.

## Convolution type

Over all runs in eval mode, GraphConv collapses at shallower depths than GCN and GAT on the two node-classification datasets. On Peptides-func the order is reversed at low depth.

| Collapse rate | GCN | GAT | GraphConv |
|---|---|---|---|
| Amazon-ratings, depth 16 | 5% | 10% | 90% |
| ogbn-arxiv, depth 8 | 0% | 0% | 85% |
| Peptides-func, depth 4 | 64% | 46% | 0% |

## Strategy

Collapse rate over all depths, eval mode. The BatchNorm version of each strategy gives nearly the same values in this mode. U-Net was only run with BatchNorm.

| Strategy | Amazon-ratings | ogbn-arxiv | Peptides-func |
|---|---|---|---|
| None | 24% | 40% | 72% |
| DropEdge | 24% | 40% | 72% |
| AFRC | 24% | 40% | 74% |
| SBP | 20% | 25% | 65% |
| Residual | 41% | 52% | 63% |
| U-Net (with BatchNorm) | 12% | 15% | 13% |
| GraphCON | 12% | 15% | 2% |

- **DropEdge** drops no edges in eval mode, so it equals no strategy by construction. In train mode it lowers the rate to 20%, 33% and 9%.
- **AFRC** barely changes the initial rank on the two node-classification datasets (at most 3%).
- **Residual** models have a high rank when shallow and a very low one when deep: on Amazon-ratings the median falls from 89 at depth 2 to 1.4 at depth 64.
- **The two kinds of collapse differ in their gradients.** In the depth-32 GCN and GAT models checked, the first-layer gradient norm is between 8e-7 and 6e-5 with no strategy, and between 1e4 and 4e5 with residual connections. This fits residual models still being trainable after starting collapsed, but was not tested directly.

## Does initial collapse prevent interpolation?

Runs **without BatchNorm**, where both modes agree apart from DropEdge. Classified by eval-mode rank:

| Interpolating runs | Amazon-ratings | ogbn-arxiv | Peptides-func |
|---|---|---|---|
| Started collapsed | 0/73 | 16/101 | 0/188 |
| Did not start collapsed | 20/233 | 5/186 | 0/136 |
| Non-finite | 0/18 | 0/36 | - |

- **Collapse is not decisive.** The 16 ogbn-arxiv runs are all residual models at depths 16-64, 9 GCN and 7 GAT.
- **Avoiding collapse is not enough.** No Peptides-func run without BatchNorm interpolates, collapsed or not.
- **Amazon-ratings does not separate depth from collapse.** Its 20 interpolating runs without BatchNorm all have depth 8 or less, where nothing is collapsed. At depth 16 and above none interpolate, including the 71 that are finite and not collapsed.

**With BatchNorm, use the train-mode numbers.** Eval mode suggests that interpolating Amazon-ratings models collapse *more* often (23 of 24 finite ones at depth 16 and above). All 23 use BatchNorm, and none is collapsed in train mode.

These are associations across architectures, not a controlled test of the effect of initial rank.

## Non-finite runs

All are GraphConv. There are none on Peptides-func or at depths not listed.

| Dataset | Depth | Eval mode | Train mode |
|---|---|---|---|
| Amazon-ratings | 64 | 39/117 | 18/117 |
| ogbn-arxiv | 32 | 39/116 | 18/116 |
| ogbn-arxiv | 64 | 39/116 | 18/116 |

In eval mode every GraphConv run at these depths is non-finite. In train mode only those without BatchNorm are. The rates there describe GCN and GAT only (eval), or leave out GraphConv without BatchNorm (train), so they are not directly comparable with shallower depths. This is why the ogbn-arxiv train-mode rate dips from 22% at depth 16 to 20% at depth 32.

## Do the rebuilt models match the trained ones?

**Yes on Amazon-ratings and ogbn-arxiv.** On these datasets an epoch is a single step, and the warm-up learning rate is 0 at the first step, so the rank logged after it should equal the initial rank for models without BatchNorm. Across all 593 finite runs of this kind, the median difference is 0.01%, the largest is 2.9%, and only 3 differ by more than 2%.

**Peptides-func has weaker evidence**, because its weights have already changed when the first rank is logged. Only gradients could be compared.

The sample check (GCN and GAT, depths 8 and 32, seed 42, four strategies) had no blocking failures:

| Dataset | Pass every check | Mismatches |
|---|---|---|
| Amazon-ratings | 14/16 | GAT depth 32: `residual` (train vs eval rank), `batchnorm` (first-layer gradient) |
| ogbn-arxiv | 13/16 | GAT depth 32: `residual`, `batchnorm`, `batchnorm_residual` (gradients) |
| Peptides-func | 10/16 | First-layer gradient only: five of eight at depth 32, and GCN `batchnorm_residual` at depth 8 |

The gradient tolerance is 10%. The largest mismatch is the Peptides-func GCN `batchnorm_residual` at depth 32: 2,028 against 282 logged. Its last-layer gradient agrees within 2%. On Peptides-func every last-layer gradient is within tolerance. The mismatches are mostly in deep models with large first-layer gradients, where small numerical differences can be amplified; that cause was not tested.

## Limitations

- **Eval-mode runs are not independent.** Several strategies give nearly identical untrained models: none, DropEdge and their BatchNorm versions, plus AFRC on the node-classification datasets. The all-runs rate therefore weights the plain architecture heavily. The per-strategy rates avoid this.
- **The threshold matters, most on Peptides-func.** Without BatchNorm, moving it from 2 to 4 changes the collapse rate from 15% to 32% (Amazon-ratings), 29% to 45% (ogbn-arxiv) and 24% to 72% (Peptides-func).
- **Three seeds per configuration**, and few interpolating runs at some depths (3 finite ones on Amazon-ratings at depth 64 in eval mode).
- **Diverged runs count as not interpolating.** This includes 19 on Peptides-func.
- **Two ogbn-arxiv configurations are missing:** GAT `batchnorm_residual` at depth 64 (seed 42) and GAT `afrc` at depth 32 (seed 44).

## Files

- `init_collapse_<dataset>.csv`: all metrics for every run, in both modes
- `plots/init_collapse/`: PDF figures, and tables as CSV (per depth) and LaTeX
- `init_collapse_checks_<dataset>.txt`: comparison with the training logs
- `scripts/submit_init_collapse.sh`: reproduces everything (LSF job 31145037, 30 minutes on one A100)
