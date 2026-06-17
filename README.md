# Overaparameteriazation of Graph Models

# Quick Start
clone and install dependencies:

```bash
git clone <ssh url>
uv sync
```

### (Optional) Install pre-commit

```bash
pre-commit install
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
- **Oversmoothing mitigation strategies** (`strategy@model.network.strategy`, code in `oversmoothing/`): `none`, `batchnorm`, `residual`, `unet` (mirrored long skips), `jumping_knowledge`, `sbp` (signed graphs / structurally balanced propagation). Batch normalization can also be **stacked** with any other strategy via the composite configs `batchnorm_residual`, `batchnorm_unet`, `batchnorm_jumping_knowledge`, `batchnorm_sbp` (a `CompositeStrategy` chains the per-layer hooks). To build other combinations, write a config targeting `graph_overparam.oversmoothing.CompositeStrategy` with a `strategies` list.
- **Depth** (`model.network.num_layers`).
- **Datasets** (`experiment=...`): main: `pubmed`, `chameleon` (transductive node classification); proof of concept: `peptides_func`, `peptides_struct`, `pascalvoc_sp`, `coco_sp` (LRGB). All download automatically into `DATA_PATH` on first use.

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

Generate the figures from logged runs:

```bash
python -m graph_overparam.plots.main_results --project graph_overparam   # accuracy vs depth grid
python -m graph_overparam.plots.interpolation --project graph_overparam --dataset pubmed
```

The main results plot defaults to validation accuracy (`--metric val_acc`). Train-phase runs
also log the final test metrics (the val-best checkpoint is evaluated on the test set after
fitting, controlled by `test_after_fit`), so pass `--metric test_acc` explicitly to plot test
accuracy instead.

The main-results and interpolation sweeps log to the same project but tag their runs with
`run_kind` (`main_results` / `interpolation`). The plots filter on it automatically — the grid
excludes interpolation runs, and the interpolation plot keeps only `run_kind=interpolation`
(override with `--kind any`). The interpolation plot also has a `--limit` (default 20) since it
fetches per-run history.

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
