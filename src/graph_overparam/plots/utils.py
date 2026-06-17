"""
Helpers for pulling logged runs out of Weights & Biases for plotting.

These query the W&B GraphQL endpoint directly (with the API key from `.netrc` or the
`WANDB_API_KEY` env variable) rather than going through `wandb.Api()`. Two reasons:
* `wandb.Api()` routes through the wandb-core service, which iterates runs slowly
  (a full project of several hundred runs can take minutes / time out), whereas a
  batched GraphQL query returns 200 runs per round trip.
* The core service has also been observed to reject some scoped `wandb_v1_` API keys
  with a "relogin required" error even when the key is valid for the GraphQL endpoint.

Talking to GraphQL directly avoids both problems while using the same official API.
"""

import base64
import json
import logging
import netrc
import os
import urllib.parse
import urllib.request

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

WANDB_BASE_URL = os.getenv("WANDB_BASE_URL", "https://api.wandb.ai")

ARCH_LABELS = {"gnn": "GNN", "gcn": "GCN", "gat": "GAT"}

STRATEGY_LABELS = {
    "NoStrategy": "None",
    "BatchNormStrategy": "BatchNorm",
    "ResidualStrategy": "Residual",
    "UNetSkipStrategy": "U-Net skips",
    "JumpingKnowledgeStrategy": "Jumping knowledge",
    "SBPStrategy": "SBP",
}


def _api_key() -> str:
    """The W&B API key, from `WANDB_API_KEY` or the `.netrc` entry for the host."""
    key = os.getenv("WANDB_API_KEY")
    if key:
        return key
    host = urllib.parse.urlparse(WANDB_BASE_URL).hostname or "api.wandb.ai"
    auth = netrc.netrc().authenticators(host)
    if auth is None:
        raise RuntimeError(
            f"No W&B credentials found. Set WANDB_API_KEY or run `wandb login` (no '{host}' entry in ~/.netrc)."
        )
    return auth[2]


def _resolve_entity(entity: str | None) -> str:
    """Use the given entity, else `WANDB_ENTITY` from the environment / `.env`."""
    resolved = entity or os.getenv("WANDB_ENTITY")
    if not resolved:
        raise RuntimeError("No entity given and WANDB_ENTITY is not set.")
    return resolved


def _gql(query: str, variables: dict) -> dict:
    """Execute a GraphQL query against the W&B endpoint and return the `data` payload."""
    token = base64.b64encode(f"api:{_api_key()}".encode()).decode()
    request = urllib.request.Request(
        f"{WANDB_BASE_URL}/graphql",
        data=json.dumps({"query": query, "variables": variables}).encode(),
        headers={"Authorization": f"Basic {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if payload.get("errors"):
        raise RuntimeError(f"W&B GraphQL error: {payload['errors']}")
    return payload["data"]


def _dewrap_config(config: dict) -> dict:
    """
    W&B stores each top-level config key as `{"value": ..., "desc": ...}`.
    Unwrap to the plain nested config dict (matching what `wandb.Api().run.config` returns).
    """
    return {k: (v["value"] if isinstance(v, dict) and "value" in v else v) for k, v in config.items()}


_RUNS_QUERY = """
query Runs($entity: String!, $project: String!, $cursor: String) {
  project(name: $project, entityName: $entity) {
    runs(first: 200, after: $cursor) {
      edges { node { name state config summaryMetrics } }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""

_HISTORY_QUERY = """
query History($entity: String!, $project: String!, $run: String!, $samples: Int!) {
  project(name: $project, entityName: $entity) {
    run(name: $run) { history(samples: $samples) }
  }
}
"""


def strategy_label(strategy_cfg: dict) -> str:
    """
    Human-readable label for a strategy config. Composite strategies are rendered as
    their sub-strategy labels joined with '+' (e.g. "BatchNorm + Residual").
    """
    target = strategy_cfg["_target_"].split(".")[-1]
    if target == "CompositeStrategy":
        return " + ".join(strategy_label(sub) for sub in strategy_cfg["strategies"])
    return STRATEGY_LABELS.get(target) or target


def run_record(name: str, config: dict, summary: dict) -> dict | None:
    """
    Build a flat record (dataset, architecture, strategy, depth, seed, summary metrics)
    from a run's config and summary. Returns None for runs that are not graph_overparam runs.
    """
    config = _dewrap_config(config)
    try:
        network = config["model"]["network"]
        record = {
            "name": name,
            "dataset": config["task_name"],
            "arch": network["conv_type"],
            "strategy": strategy_label(network["strategy"]),
            "depth": network["num_layers"],
            "seed": config.get("seed", None),
        }
    except (KeyError, TypeError):
        logger.warning("Skipping run %s: not a graph_overparam run.", name)
        return None

    record.update({k: v for k, v in summary.items() if not k.startswith("_")})
    return record


def fetch_records(entity: str | None, project: str) -> list[dict]:
    """Fetch all finished runs of a W&B project as flat records (see `run_record`)."""
    entity = _resolve_entity(entity)
    records: list[dict] = []
    cursor = None
    while True:
        data = _gql(_RUNS_QUERY, {"entity": entity, "project": project, "cursor": cursor})
        proj = data["project"]
        if proj is None:
            raise RuntimeError(f"Could not find project '{entity}/{project}'.")
        runs = proj["runs"]
        for edge in runs["edges"]:
            node = edge["node"]
            if node["state"] != "finished":
                continue
            record = run_record(node["name"], json.loads(node["config"]), json.loads(node["summaryMetrics"]))
            if record is not None:
                records.append(record)
        if not runs["pageInfo"]["hasNextPage"]:
            break
        cursor = runs["pageInfo"]["endCursor"]

    logger.info("Fetched %d usable runs from %s/%s.", len(records), entity, project)
    return records


def fetch_history(
    entity: str | None, project: str, run_name: str, key: str, samples: int = 1000
) -> tuple[list[float], list[float]]:
    """
    Fetch the logged history of a single metric for one run.
    Returns (steps, values) for the rows where `key` is present.
    """
    entity = _resolve_entity(entity)
    data = _gql(_HISTORY_QUERY, {"entity": entity, "project": project, "run": run_name, "samples": samples})
    run = data["project"]["run"]
    steps: list[float] = []
    values: list[float] = []
    if run is None:
        return steps, values
    for line in run["history"]:
        row = json.loads(line)
        if key in row and row[key] is not None:
            steps.append(row.get("_step"))
            values.append(row[key])
    return steps, values
