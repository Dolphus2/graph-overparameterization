# Overaparameteriazation of Graph Models

# Quick Start
clone and install dependencies:

```bash
git clone <ssh url>
uv sync
```

After cloning, run the `build` task to sync the environment, install pre-commit, and scaffold a
`.env` file — then fill in the environment variables (`DATA_PATH`, `WANDB_ENTITY`, etc.) as required:

```bash
invoke build
```

## Running Experiments

- Run an experiment:

```bash
python main.py experiment=<experiment-name>
```

- Override arguments on the command line:

```bash
python main.py experiment=<experiment-name> data.batch_size=2
```

- Run with compiled model:

```bash
python main.py experiment=<experiment-name> compile=True
```

- Continue a previous training run using W&B run ID + checkpoint file:

```bash
python main.py experiment=<experiment-name> continue_from_id=<id> ckpt_filepath=<filepath>
```

- Start a new run but initialize from another checkpoint:

```bash
python main.py experiment=<experiment-name> ckpt_filepath=<filepath>
```

## Graph Overparameterization Experiments

The current pipeline studies overparameterized graph models and oversmoothing mitigation strategies:

- **Architectures** (`model.network.conv_type`): `gnn` (GraphConv), `gcn` (GCNConv), `gat` (GATConv) — one flexible network in `networks/graph.py`.
- **Oversmoothing mitigation strategies** (`strategy@model.network.strategy`, code in `oversmoothing/`): `none`, `batchnorm`, `residual`, `unet` (mirrored long skips), `jumping_knowledge`, `sbp` (signed graphs / structurally balanced propagation), `dropedge` (random edge dropping, Rong et al. 2020), `contranorm` (contrastive normalization, Guo et al. 2023), `afrc` (Augmented Forman-Ricci curvature rewiring, Fesser & Weber 2023), `graphcon` (graph-coupled oscillator dynamics, Rusch et al. 2022) and `sheaf` (diagonal Neural Sheaf Diffusion add-on, Bodnar et al. 2022). A **faithful, network-level** Neural Sheaf Diffusion (learned `d`-dimensional stalks, diagonal/general/orthogonal restriction maps, normalized sheaf Laplacian) is also available as a separate architecture via `model=sheaf_model` (see `networks/sheaf.py`), e.g. `train experiment=chameleon model=sheaf_model model.network.restriction=orthogonal`. Batch normalization can also be **stacked** with any other strategy via the composite configs `batchnorm_residual`, `batchnorm_unet`, `batchnorm_jumping_knowledge`, `batchnorm_sbp` (a `CompositeStrategy` chains the per-layer hooks). To build other combinations, write a config targeting `graph_overparam.oversmoothing.CompositeStrategy` with a `strategies` list. New strategies subclass `OversmoothingStrategy` and hook into the conv loop (`begin`/`edge_index`/`post_conv`/`finalize`).
- **Depth** (`model.network.num_layers`) and **width** (`model.network.hidden_channels`).
- **Initialization** (`model.network.he_init`): set `true` for He/Kaiming-normal init of all linear weights instead of the convs' defaults.
- **Datasets** (`experiment=...`): node classification: `pubmed`, `chameleon`; heterophilous (Platonov et al. 2023): `roman_empire`, `amazon_ratings`, `chameleon_filtered` (duplicate-free); large-scale: `ogbn_arxiv` (OGB). Graph-level: `peptides_func`, `peptides_struct`, `pascalvoc_sp`, `coco_sp` (LRGB) and `ogbg_molhiv` (OGB molecular property prediction). All download automatically into `DATA_PATH` on first use (OGB datasets require the `ogb` package, already a dependency).

Example run:

```bash
python -m graph_overparam experiment=pubmed model.network.conv_type=gat \
    model.network.num_layers=16 strategy@model.network.strategy=residual
```

Sweep the full architecture x strategy x depth grid (edit the `experiment=` line in the sweep file to change dataset):

```bash
wandb sweep configs/sweeps/main_results.yaml && wandb agent <sweep_id>
wandb sweep configs/sweeps/interpolation.yaml && wandb agent <sweep_id>  # appendix: 0 training error
```

### Running sweeps under a wall-time limit

Grid sweeps resume for free: re-running `wandb agent <sweep_id>` only runs the configs not yet
done. On a cluster with a hard wall-time limit, use `scripts/run_sweep.sh <sweep_id>`, which runs
one run at a time and stops *before* starting a run that would not finish in the budget (so no run
is killed mid-training). Re-submitting the same command resumes the sweep:

```bash
WALL_LIMIT_SEC=86400 SAFETY_MARGIN_SEC=1800 scripts/run_sweep.sh <sweep_id>
```

To chain jobs so the next starts automatically when one ends (SLURM), submit with
`--dependency=afterany:<prev_jobid>`, each job calling `run_sweep.sh` with the same sweep id (see
the header of the script).

Generate the figures from logged runs:

```bash
python -m graph_overparam.plots.main_results --project graph_overparam   # accuracy vs depth grid
# fraction of runs that (near-)interpolate vs depth (train_error <= --interpolation-tol):
python -m graph_overparam.plots.main_results --sweeps <sweep_id> --metric interpolated --interpolation-tol 0.01
python -m graph_overparam.plots.interpolation --project graph_overparam --dataset pubmed
```

The main results plot (`main_results.py`) plots any logged metric vs depth, one line per
strategy, in an architecture-by-dataset grid — so the same script produces the **model
capacity** plots and the **oversmoothing measure** plots, just with a different `--metric`:

```bash
python -m graph_overparam.plots.main_results --metric train_error      # capacity: training error vs depth
python -m graph_overparam.plots.main_results --metric dirichlet_energy # oversmoothing vs depth
python -m graph_overparam.plots.main_results --metric effective_rank
python -m graph_overparam.plots.main_results --metric mad
python -m graph_overparam.plots.main_results --metric zero_fraction    # degree of 0-collapse
```

**Oversmoothing measures.** During validation, `OversmoothingCallback` (in the `graph`
callbacks group, used by every graph experiment) logs diagnostics on the final node
embedding: `dirichlet_energy`, `mad`, `effective_rank` (smoothness / rank collapse) and
`zero_fraction`, `feature_norm` (collapse to the zero vector). Plotting these vs depth shows
how fast each strategy oversmooths and whether it limits capacity.

**Two test setups.** When `test_after_fit` is on, each run logs test metrics twice: for the
final-epoch weights (`test_acc_final`, `test_error_final`, ...) and for the early-stopping /
val-best checkpoint (`test_acc_earlystop`, ...). Produce the main results plot for each:

```bash
python -m graph_overparam.plots.main_results --metric test_error_final
python -m graph_overparam.plots.main_results --metric test_error_earlystop
```

The default metric is `val_acc`.

The main-results and interpolation sweeps log to the same project but tag their runs with
`run_kind` (`main_results` / `interpolation`). The plots filter on it automatically — the grid
excludes interpolation runs, and the interpolation plot keeps only `run_kind=interpolation`
(override with `--kind any`). The interpolation plot also has a `--limit` (default 20) since it
fetches per-run history.

To restrict a plot (or a backup) to specific runs — e.g. to ignore older or crashed runs —
pass `--sweeps <id> [<id> ...]` and/or `--tags <tag> [<tag> ...]`. These are applied as a
server-side W&B filter (always together with `state == finished`, so crashed runs are excluded):

```bash
python -m graph_overparam.plots.main_results --sweeps abc123 def456
python -m graph_overparam.plots.main_results --tags v2
```

### Offline / cached plotting

The plots query the W&B GraphQL API directly (see `plots/utils.py` for why). To freeze the data
behind a figure or work offline, back a project up to a JSON file and point the plots at it:

```bash
python -m graph_overparam.plots.backup --project graph_overparam --output plots/cache.json
python -m graph_overparam.plots.main_results --cache plots/cache.json
python -m graph_overparam.plots.interpolation --cache plots/cache.json --dataset pubmed
```

`backup` stores run configs + summary metrics and, unless `--no-history` is passed, the per-run
history needed by the interpolation plot.

## Invoke Tasks

Run tasks with:

```bash
invoke <task-name>
```

Available tasks are defined in `tasks.py`. For example:

```bash
invoke format
```

## Fill out `.env`

Add relevant API keys and paths (local data path, Weights & Biases, Hugging Face, etc.).
Typical keys: `DATA_PATH`, `WANDB_ENTITY`, `WANDB_API_KEY`, `HF_TOKEN`.
