# Learning-rate sensitivity

**Question.** Do the differences between strategies depend on the default learning rate (LR) of 1e-3?

**Answer.**

1. **The advantage of BN over no strategy at depth 16-32 is not an LR artifact.** With the best LR per configuration, BN still leads by 0.45 on Amazon-ratings (0.47 at the default LR) and by 0.08 on Peptides-func (0.07).
2. **In shallow GCN and GAT models on Amazon-ratings it mostly is.** At depth 2-8 the lead shrinks from 0.28 to 0.06.
3. **BN against residual connections changes sides on Amazon-ratings.** At the default LR, BN fits better in 11 of 18 configurations and worse in 4. With the best LR it is better in 3 and worse in 12. On Peptides-func BN stays ahead (13 better, 1 worse).
4. **BN + residual is the least sensitive on Amazon-ratings.** At depth 16-64 its accuracy stays at or above 0.96 for every LR tested, a factor of 100. Its deep Peptides-func runs are mostly missing.
5. **Part of the drop of deep BN models on Peptides-func comes from the LR.** GAT at depth 32 goes from 0.885 at 1e-3 to 0.988 at 3e-4. At depth 64 a lower LR helps but does not close the gap.

"Better" and "worse" mean a difference in mean training accuracy above 0.01.

## Setup

- **Grid:** LR 1e-4, 3e-4, 1e-3 (default), 3e-3, 1e-2; strategies none, residual, BN, BN + residual; GraphConv, GCN, GAT; depths 2-64; seeds 42 and 43. That is 720 runs per dataset.
- **Budget control:** BN at the default LR with twice the epochs, 36 runs per dataset.
- **Fixed:** width 128, dropout 0, He initialization of the encoder and decoder (`he_init=true`; the graph convolutions keep the PyG default), AdamW without weight decay, 5% warm-up with cosine decay, gradient clipping at 1. 2,000 epochs on Amazon-ratings, 100 on Peptides-func.
- **Training accuracy:** train mode, mean over the batches of the final epoch. It is per label on Peptides-func, where 0.86 is about the level of models that learn nothing.
- **Best LR:** highest mean training accuracy per dataset, architecture, strategy and depth. For test scores it is chosen by validation score.

## Default against best learning rate

![Training accuracy](lr_sensitivity_train_acc.png)

*Mean of two seeds, band from the lower to the higher seed. Dotted line: 0.99. Points where a seed failed are left out.*

Mean training accuracy over the three architectures, default -> best LR:

| Depth | none | residual | BN | BN + residual |
|---|---|---|---|---|
| Amazon-ratings, 2-8 | 0.750 -> 0.909 | 0.863 -> 0.999 | 0.968 -> 0.983 | 0.992 -> 0.999 |
| Amazon-ratings, 16-32 | 0.472 -> 0.503 | 0.791 -> 0.864 | 0.943 -> 0.957 | 0.993 -> 0.998 |
| Amazon-ratings, 64 | 0.348 -> 0.394 | 0.734 -> 0.754 | 0.571 -> 0.638 | 0.993 -> 0.996 |
| Peptides-func, 2-8 | 0.898 -> 0.906 | 0.894 -> 0.902 | 0.924 -> 0.927 | 0.898 -> 0.907 |
| Peptides-func, 16-32 | 0.894 -> 0.905 | 0.909 -> 0.924 | 0.965 -> 0.989 | incomplete |
| Peptides-func, 64 | 0.873 -> 0.881 | 0.918 -> 0.937 | 0.891 -> 0.942 | incomplete |

Configurations reaching a mean training accuracy of 0.99 on Amazon-ratings, out of 18:

| | none | residual | BN | BN + residual |
|---|---|---|---|---|
| Default LR | 0 | 3 | 2 | 11 |
| Best LR | 2 | 15 | 3 | 18 |

On Peptides-func only BN with GraphConv reaches 0.99: at depths 8 and 16 with the default LR, and also at 32 with the best.

- **Residual connections need a higher LR.** On Amazon-ratings, every residual GCN and GAT reaches at least 0.99 with the best LR, at all depths. BN alone never does with these two architectures.
- **GraphConv without BN does not train at depth 32 and 64 on Amazon-ratings,** with or without residual connections, at any LR. At depth 64 the loss is not finite. This is where BN is needed.

## Which learning rate is best

![Heatmaps](lr_sensitivity_heatmap.png)

*Color scales differ between the datasets. No dot is drawn where all learning rates give the same result or only one is available.*

- **Without residual connections, the best LR falls with depth in most cases.** On Peptides-func, BN prefers 1e-3 to 1e-2 at depth 2 and 1e-4 to 3e-4 at depth 64. GraphConv with BN on Amazon-ratings is an exception: 1e-2 is best from depth 4 on. A single LR for all depths therefore overstates the drop with depth.
- **Residual models mostly prefer the highest LR tested,** in 12 of 18 configurations on each dataset.

## Twice the epochs

![Budget control](lr_sensitivity_budget.png)

| BN, mean training accuracy | Default | 2x epochs | Best LR |
|---|---|---|---|
| Amazon-ratings, 2-8 | 0.968 | 0.981 | 0.983 |
| Amazon-ratings, 16-32 | 0.943 | 0.964 | 0.957 |
| Amazon-ratings, 64 | 0.571 | 0.578 | 0.638 |
| Peptides-func, 2-8 | 0.924 | 0.936 | 0.927 |
| Peptides-func, 16-32 | 0.965 | 0.981 | 0.989 |
| Peptides-func, 64 | 0.891 | 0.903 | 0.942 |

Longer training gives small gains up to depth 32. At depth 64 it helps GraphConv, but not GCN or GAT.

## Test scores

![Test scores](lr_sensitivity_test.png)

*Final-epoch weights. Best LR chosen by validation score.*

- **Amazon-ratings:** tuning changes little. Averaged over depth 2-8, all strategies are between 0.49 and 0.50 with the chosen LR. At depth 16-64, BN + residual is highest (0.502), against 0.483 for BN, 0.453 for residual and 0.399 for none. The residual mean is pulled down by GraphConv.
- **Peptides-func:** tuning matters more. BN at depth 16-64 goes from 0.516 to 0.619 AP and stays above residual (0.534) and none (0.396).

## Limitations

- **The Peptides-func runs do not match the initialization of the main figure,** which uses `he_init=false` for this dataset. Sweep `50r2opmz` repeats the grid with `he_init=false` and should replace these results once finished.
- **Only datasets with a default LR of 1e-3 were tested.** The main sweeps on ogbn-arxiv, PubMed and Chameleon use 1e-2, so these results do not cover them directly.
- **47 of 720 Peptides-func runs failed,** 44 with BN + residual at depth 32 and 64 and 3 with BN at depth 64. All stopped in the logging callback (`eval_train_metrics.py`, `multilabel_ap`), because the eval-mode outputs were NaN or infinite. In 45 runs the training loss was still finite (0.13-0.37), so these are missing results and not evidence of failed training. The other two, GAT with BN at depth 64 and LR 1e-2, diverged: their training loss is NaN. No conclusion is possible for BN + residual at depth 32 and 64 there. Where only some learning rates finished, "best" is chosen among those.
- **BN + residual has exploding validation loss on Peptides-func in every run at depth 8 and above,** including those that finished (median final value 5e19 at depth 16). Its eval-mode and test scores there come from models with extreme outputs and should be read with care. The train-mode accuracy used in the main figures is not affected.
- **The best LR is often at the edge of the grid.** 1e-2 is best in 9 of 18 configurations without a strategy on Amazon-ratings, so an even higher LR might shrink the shallow gap further.
- **Two seeds, and the best of five is optimistic.** Choosing the LR on one seed and scoring on the other changes the means over depth 2-8 and 16-64 by at most 0.01. The largest single change is GraphConv with BN at depth 64 on Amazon-ratings, 0.753 to 0.675.
- **Residual GAT at depth 64 on Amazon-ratings is unstable.** At the default LR both seeds reach 0.97 here, but in the main experiments the same settings gave 0.27, 0.37 and 0.97. Runs either overflow early or train normally. Its curve over LR should not be read closely.
- **Agreement with the main experiments:** the 144 Amazon-ratings runs at the default LR have a median difference of 0.000 from the same configuration and seed there. 9 differ by more than 0.02, including the two above.

## Files

- `appendix.tex`: draft appendix paragraph with figures
- `plots/lr_sensitivity/`: figures (PDF and PNG) and `lr_sensitivity_runs.csv` with all 1,512 runs
- `scripts/plot_lr_sensitivity.py`: redraws the figures; `--refresh` downloads the data again
- W&B sweeps: `iil5hq0o`, `jv1dv03o` (Amazon-ratings), `2x1utb58`, `xvs2jyuq` (Peptides-func)
