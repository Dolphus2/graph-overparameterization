import pytest
import torch
from torch_geometric.data import Batch, Data

from graph_overparam.datasets import SelectMaskSplit
from graph_overparam.lightning_modules import GraphPredictionModule, NodeClassificationModule
from graph_overparam.networks import GraphNetwork
from graph_overparam.networks.graph import CONV_TYPES
from graph_overparam.oversmoothing import (
    BatchNormStrategy,
    CompositeStrategy,
    JumpingKnowledgeStrategy,
    NoStrategy,
    ResidualStrategy,
    SBPStrategy,
    UNetSkipStrategy,
)
from graph_overparam.oversmoothing.metrics import (
    dirichlet_energy,
    effective_rank,
    feature_norm,
    mad,
    zero_fraction,
)

IN_CHANNELS = 8
NUM_CLASSES = 3
STRATEGIES = [
    NoStrategy,
    BatchNormStrategy,
    ResidualStrategy,
    UNetSkipStrategy,
    JumpingKnowledgeStrategy,
    SBPStrategy,
]


def make_node_graph(num_nodes: int = 20) -> Data:
    """A small random graph with node labels and train/val/test masks."""
    edge_index = torch.randint(0, num_nodes, (2, 4 * num_nodes))
    data = Data(
        x=torch.randn(num_nodes, IN_CHANNELS),
        edge_index=edge_index,
        y=torch.randint(0, NUM_CLASSES, (num_nodes,)),
    )
    perm = torch.randperm(num_nodes)
    for key, idx in (("train_mask", perm[:10]), ("val_mask", perm[10:15]), ("test_mask", perm[15:])):
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        mask[idx] = True
        setattr(data, key, mask)
    return data


def make_graph_batch(num_graphs: int = 4) -> Batch:
    """A batch of small random graphs with graph-level class labels."""
    graphs = []
    for _ in range(num_graphs):
        num_nodes = int(torch.randint(5, 12, (1,)))
        graphs.append(
            Data(
                x=torch.randn(num_nodes, IN_CHANNELS),
                edge_index=torch.randint(0, num_nodes, (2, 3 * num_nodes)),
                y=torch.randint(0, NUM_CLASSES, (1,)),
            )
        )
    return Batch.from_data_list(graphs)


@pytest.mark.parametrize("conv_type", list(CONV_TYPES))
@pytest.mark.parametrize("strategy_cls", STRATEGIES)
def test_network_forward_backward(conv_type, strategy_cls):
    data = make_node_graph()
    network = GraphNetwork(
        in_channels=IN_CHANNELS,
        out_channels=NUM_CLASSES,
        hidden_channels=16,
        num_layers=4,
        conv_type=conv_type,
        strategy=strategy_cls(),
    )
    out = network(data)
    assert out.shape == (data.num_nodes, NUM_CLASSES)
    out.sum().backward()


@pytest.mark.parametrize("num_layers", [1, 2, 3, 8])
@pytest.mark.parametrize("strategy_cls", [UNetSkipStrategy, JumpingKnowledgeStrategy, SBPStrategy])
def test_strategies_at_various_depths(num_layers, strategy_cls):
    data = make_node_graph()
    network = GraphNetwork(
        in_channels=IN_CHANNELS,
        out_channels=NUM_CLASSES,
        hidden_channels=16,
        num_layers=num_layers,
        strategy=strategy_cls(),
    )
    assert network(data).shape == (data.num_nodes, NUM_CLASSES)


@pytest.mark.parametrize("other_cls", [ResidualStrategy, UNetSkipStrategy, JumpingKnowledgeStrategy, SBPStrategy])
def test_batchnorm_composes_with_other_strategies(other_cls):
    data = make_node_graph()
    strategy = CompositeStrategy([BatchNormStrategy(), other_cls()])
    network = GraphNetwork(
        in_channels=IN_CHANNELS,
        out_channels=NUM_CLASSES,
        hidden_channels=16,
        num_layers=4,
        strategy=strategy,
    )
    # the composite still contains a BatchNorm with per-layer norms
    assert any(isinstance(m, BatchNormStrategy) for m in strategy.strategies)
    out = network(data)
    assert out.shape == (data.num_nodes, NUM_CLASSES)
    out.sum().backward()


def test_composite_width_multiplier_propagates_to_decoder():
    strategy = CompositeStrategy([BatchNormStrategy(), JumpingKnowledgeStrategy(mode="cat")])
    network = GraphNetwork(
        in_channels=IN_CHANNELS,
        out_channels=NUM_CLASSES,
        hidden_channels=16,
        num_layers=4,
        strategy=strategy,
    )
    assert strategy.width_multiplier == 4
    assert network.decoder.in_features == 16 * 4
    assert network(make_node_graph()).shape[1] == NUM_CLASSES


def test_jumping_knowledge_cat_widens_decoder():
    data = make_node_graph()
    network = GraphNetwork(
        in_channels=IN_CHANNELS,
        out_channels=NUM_CLASSES,
        hidden_channels=16,
        num_layers=4,
        strategy=JumpingKnowledgeStrategy(mode="cat"),
    )
    assert network.decoder.in_features == 16 * 4
    assert network(data).shape == (data.num_nodes, NUM_CLASSES)


def test_sbp_without_masks_uses_feature_similarity():
    batch = make_graph_batch()
    network = GraphNetwork(
        in_channels=IN_CHANNELS,
        out_channels=NUM_CLASSES,
        hidden_channels=16,
        num_layers=2,
        strategy=SBPStrategy(),
        readout="mean",
    )
    assert network(batch).shape == (batch.num_graphs, NUM_CLASSES)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sbp_post_conv_low_precision(dtype):
    """SBP must handle low-precision activations: sparse mm has no bf16/fp16 CUDA kernel."""
    data = make_node_graph()
    strategy = SBPStrategy()
    strategy.setup(IN_CHANNELS, 2)
    strategy.begin(data)

    h = torch.randn(data.num_nodes, IN_CHANNELS, dtype=dtype)
    out = strategy.post_conv(h, h, 0)
    assert out.dtype == dtype
    assert torch.isfinite(out.float()).all()


def test_sbp_network_under_autocast():
    """SBP must run under mixed-precision autocast (sparse mm is forced to fp32 internally)."""
    data = make_node_graph()
    network = GraphNetwork(
        in_channels=IN_CHANNELS, out_channels=NUM_CLASSES, hidden_channels=16, num_layers=3, strategy=SBPStrategy()
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = network(data)
    assert out.shape == (data.num_nodes, NUM_CLASSES)
    assert torch.isfinite(out.float()).all()


def test_oversmoothing_metrics_on_constant_features():
    """Constant features = maximally oversmoothed: zero energy/MAD, rank 1."""
    num_nodes = 20
    edge_index = torch.randint(0, num_nodes, (2, 4 * num_nodes))
    x = torch.ones(num_nodes, 5)

    assert torch.isclose(dirichlet_energy(x, edge_index), torch.tensor(0.0))
    assert torch.isclose(mad(x, edge_index), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(effective_rank(x), torch.tensor(1.0), atol=1e-4)


def test_oversmoothing_metrics_distinguish_smooth_from_varied():
    num_nodes = 30
    edge_index = torch.randint(0, num_nodes, (2, 5 * num_nodes))
    varied = torch.randn(num_nodes, 8)
    smooth = torch.ones(num_nodes, 8) + 0.01 * torch.randn(num_nodes, 8)

    assert dirichlet_energy(varied, edge_index) > dirichlet_energy(smooth, edge_index)
    assert effective_rank(varied) > effective_rank(smooth)


def test_zero_collapse_metrics():
    zeros = torch.zeros(10, 4)
    assert torch.isclose(zero_fraction(zeros), torch.tensor(1.0))
    assert torch.isclose(feature_norm(zeros), torch.tensor(0.0))

    nonzero = torch.ones(10, 4)
    assert torch.isclose(zero_fraction(nonzero), torch.tensor(0.0))
    assert feature_norm(nonzero) > 0


def test_network_exposes_node_embedding():
    data = make_node_graph()
    network = GraphNetwork(in_channels=IN_CHANNELS, out_channels=NUM_CLASSES, hidden_channels=16, num_layers=3)
    network(data)
    assert network.node_embedding is not None
    assert network.node_embedding.shape == (data.num_nodes, 16)
    assert not network.node_embedding.requires_grad


def test_he_init_runs_and_changes_weights():
    kwargs = dict(in_channels=IN_CHANNELS, out_channels=NUM_CLASSES, hidden_channels=16, num_layers=2)
    torch.manual_seed(0)
    default = GraphNetwork(**kwargs)
    torch.manual_seed(0)
    he = GraphNetwork(**kwargs, he_init=True)
    assert not torch.equal(default.encoder.weight, he.encoder.weight)
    assert he(make_node_graph()).shape == (make_node_graph().num_nodes, NUM_CLASSES)


def test_gat_with_heads():
    data = make_node_graph()
    network = GraphNetwork(
        in_channels=IN_CHANNELS,
        out_channels=NUM_CLASSES,
        hidden_channels=16,
        num_layers=2,
        conv_type="gat",
        heads=4,
    )
    assert network(data).shape == (data.num_nodes, NUM_CLASSES)


def test_node_classification_module_steps():
    data = make_node_graph()
    network = GraphNetwork(in_channels=IN_CHANNELS, out_channels=NUM_CLASSES, hidden_channels=16, num_layers=2)
    module = NodeClassificationModule(network=network)

    for step in (module.training_step, module.validation_step, module.test_step):
        output = step(data, 0)
        assert output["loss"].requires_grad or step is not module.training_step
        assert 0.0 <= output["loss_output"]["acc"] <= 1.0


@pytest.mark.parametrize("task", ["multiclass", "multilabel", "regression"])
def test_graph_prediction_module_tasks(task):
    batch = make_graph_batch()
    out_channels = NUM_CLASSES if task == "multiclass" else 5
    if task != "multiclass":
        batch.y = torch.rand(batch.num_graphs, out_channels)
        if task == "multilabel":
            batch.y = (batch.y > 0.5).float()

    network = GraphNetwork(
        in_channels=IN_CHANNELS,
        out_channels=out_channels,
        hidden_channels=16,
        num_layers=2,
        readout="mean",
    )
    module = GraphPredictionModule(network=network, task=task)
    output = module.training_step(batch, 0)
    assert output["loss"].requires_grad
    if task != "regression":
        assert 0.0 <= output["loss_output"]["acc"] <= 1.0


def test_graph_prediction_module_node_level():
    """Node-level multiclass over batched graphs, as in PascalVOC-SP / COCO-SP."""
    batch = make_graph_batch()
    batch.y = torch.randint(0, NUM_CLASSES, (batch.num_nodes,))

    network = GraphNetwork(in_channels=IN_CHANNELS, out_channels=NUM_CLASSES, hidden_channels=16, num_layers=2)
    module = GraphPredictionModule(network=network, task="multiclass")
    output = module.training_step(batch, 0)
    assert output["loss"].requires_grad


def test_select_mask_split():
    data = make_node_graph()
    data.train_mask = torch.zeros(data.num_nodes, 10, dtype=torch.bool)
    data.train_mask[:, 3] = True
    transformed = SelectMaskSplit(split_idx=3)(data)
    assert transformed.train_mask.dim() == 1
    assert transformed.train_mask.all()
