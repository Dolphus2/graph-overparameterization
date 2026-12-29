import pytest
import torch
from torch_geometric.data import Batch, Data

from graph_overparam.callbacks.eval_train_metrics import multilabel_ap
from graph_overparam.datasets import SelectMaskSplit, set_split_masks
from graph_overparam.lightning_modules import GraphPredictionModule, NodeClassificationModule
from graph_overparam.networks import GraphNetwork
from graph_overparam.networks.graph import CONV_TYPES
from graph_overparam.oversmoothing import (
    AFRCRewiringStrategy,
    BatchNormStrategy,
    CompositeStrategy,
    ContraNormStrategy,
    DropEdgeStrategy,
    GraphCONStrategy,
    JumpingKnowledgeStrategy,
    NoStrategy,
    ResidualStrategy,
    SBPStrategy,
    SheafDiffusionStrategy,
    UNetSkipStrategy,
)
from graph_overparam.oversmoothing.afrc import afr3_rewire, augmented_forman_curvature, curvature_threshold_counts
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
    DropEdgeStrategy,
    ContraNormStrategy,
    AFRCRewiringStrategy,
    GraphCONStrategy,
    SheafDiffusionStrategy,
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


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_logged_metrics_are_nan_for_nonfinite_outputs(bad):
    """Outputs that overflow in eval mode must be logged as NaN, not stop the training run."""
    logits, target = torch.randn(20, 3), torch.randint(0, 2, (20, 3))
    assert 0 <= multilabel_ap(logits, target) <= 1
    logits[0, 0] = bad
    assert torch.isnan(torch.tensor(multilabel_ap(logits, target)))
    assert torch.isnan(effective_rank(logits))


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


def test_dropedge_drops_only_in_training():
    data = make_node_graph()
    strategy = DropEdgeStrategy(drop_prob=0.5)
    strategy.setup(IN_CHANNELS, 2)

    strategy.train()
    strategy.begin(data)
    dropped = strategy.edge_index(data, data.edge_index)
    assert dropped.size(1) < data.edge_index.size(1)

    strategy.eval()
    strategy.begin(data)
    kept = strategy.edge_index(data, data.edge_index)
    assert kept.size(1) == data.edge_index.size(1)


def test_dropedge_network_eval_uses_full_graph():
    data = make_node_graph()
    network = GraphNetwork(
        in_channels=IN_CHANNELS, out_channels=NUM_CLASSES, hidden_channels=16, num_layers=2, strategy=DropEdgeStrategy()
    )
    network.eval()
    assert network(data).shape == (data.num_nodes, NUM_CLASSES)


def test_contranorm_spreads_collapsed_features():
    """ContraNorm should increase the spread of near-identical (oversmoothed) features."""
    strategy = ContraNormStrategy(scale=0.5)
    strategy.setup(8, 1)
    collapsed = torch.ones(12, 8) + 0.001 * torch.randn(12, 8)
    out = strategy.post_conv(collapsed, collapsed, 0)
    # after LayerNorm + contrastive term, pairwise variance across nodes should grow
    assert out.std(dim=0).mean() > collapsed.std(dim=0).mean()


def test_afrc_curvature_on_triangle():
    # Triangle: every node has degree 2 and each edge sits on exactly 1 triangle.
    edge_index = torch.tensor([[0, 1, 2, 1, 2, 0], [1, 2, 0, 0, 1, 2]])
    adj = [{1, 2}, {0, 2}, {0, 1}]
    # AFRC = 4 - 2 - 2 + 3*1 = 3
    assert augmented_forman_curvature(adj, 0, 1) == 3
    # rewiring a triangle should return a valid symmetric edge_index
    rewired = afr3_rewire(edge_index, 3, num_iterations=2, num_add=1, num_remove=1)
    assert rewired.dim() == 2 and rewired.size(0) == 2


def test_curvature_threshold_counts_flags_bridge():
    # Two 5-cliques joined by a single bridge (0-5): the bridge is the only very negatively curved edge.
    cliques = [(a, b) for base in (0, 5) for a in range(base, base + 5) for b in range(a + 1, base + 5)]
    src, dst = zip(*(cliques + [(0, 5)]))
    edge_index = torch.tensor([src + dst, dst + src])
    num_add, num_remove = curvature_threshold_counts(edge_index, 10)
    assert num_add == 1
    assert num_remove == 0


def test_afrc_rewiring_caches():
    data = make_node_graph()
    strategy = AFRCRewiringStrategy(num_iterations=3)
    strategy.begin(data)
    first = strategy._cached_edge_index
    strategy.begin(data)
    assert strategy._cached_edge_index is first  # not recomputed for the same graph


def test_graphcon_resets_velocity_between_forwards():
    data = make_node_graph()
    strategy = GraphCONStrategy()
    strategy.setup(IN_CHANNELS, 3)
    strategy.begin(data)
    assert strategy._velocity is None
    strategy.post_conv(torch.randn(data.num_nodes, IN_CHANNELS), torch.randn(data.num_nodes, IN_CHANNELS), 0)
    assert strategy._velocity is not None
    strategy.begin(data)  # new forward
    assert strategy._velocity is None


def test_graphcon_non_degenerate_at_unit_params():
    """The IMEX step must not collapse to a plain GNN (X_n != h) at dt=alpha=gamma=1."""
    strategy = GraphCONStrategy(dt=1.0, alpha=1.0, gamma=1.0)
    strategy.setup(IN_CHANNELS, 1)
    strategy.begin(make_node_graph())
    h = torch.randn(20, IN_CHANNELS)
    h_in = torch.randn(20, IN_CHANNELS)
    out = strategy.post_conv(h, h_in, 0)
    assert not torch.allclose(out, h)


def test_sheaf_has_learnable_restriction_maps():
    data = make_node_graph()
    network = GraphNetwork(
        in_channels=IN_CHANNELS,
        out_channels=NUM_CLASSES,
        hidden_channels=16,
        num_layers=2,
        strategy=SheafDiffusionStrategy(),
    )
    # the per-layer restriction maps are trainable parameters of the network
    assert any("restriction" in name for name, _ in network.named_parameters())
    out = network(data)
    out.sum().backward()
    assert network.strategy.restriction[0].weight.grad is not None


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


def test_set_split_masks():
    """OGB-style index split -> boolean train/val/test masks (used by ogbn-arxiv)."""
    data = Data(x=torch.randn(10, 3), edge_index=torch.empty(2, 0, dtype=torch.long))
    split = {"train": torch.tensor([0, 1, 2]), "valid": torch.tensor([3, 4]), "test": torch.tensor([5, 6, 7, 8])}
    set_split_masks(data, split)
    assert data.train_mask.sum() == 3 and data.val_mask.sum() == 2 and data.test_mask.sum() == 4
    assert not (data.train_mask & data.test_mask).any()


@pytest.mark.parametrize("conv_type", list(CONV_TYPES))
def test_gradfix_init_balances_layer_gradients(conv_type):
    from graph_overparam.lightning_modules.gradfix import gradfix_init

    torch.manual_seed(0)
    network = GraphNetwork(
        in_channels=IN_CHANNELS, out_channels=NUM_CLASSES, hidden_channels=32, num_layers=32, conv_type=conv_type
    )
    module = NodeClassificationModule(network=network)
    out = gradfix_init(module, make_node_graph(200))
    assert abs(out["gradfix/g0"]) <= 0.5
    assert 0 <= out["gradfix/iterations"] <= 20
    assert out["gradfix/effective_rank"] >= 1.0
    assert all(p.grad is None for p in module.parameters())


def test_bn_gamma_init():
    network = GraphNetwork(
        in_channels=IN_CHANNELS, out_channels=NUM_CLASSES, num_layers=3, strategy=BatchNormStrategy(), bn_gamma_init=0.1
    )
    gammas = [m.weight for m in network.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    assert len(gammas) == 3 and all(torch.allclose(g, torch.full_like(g, 0.1)) for g in gammas)


def test_multilabel_ap_skips_labels_without_both_classes():
    from graph_overparam.callbacks.eval_train_metrics import multilabel_ap

    target = torch.tensor([[1, 0, 1], [0, 0, 1], [1, 0, 1], [0, 0, 1]])
    perfect = torch.tensor([[2.0, 0, 0], [-2.0, 0, 0], [1.0, 0, 0], [-1.0, 0, 0]])
    assert multilabel_ap(perfect, target) == 1.0  # labels 2 and 3 are constant and skipped
    assert multilabel_ap(-perfect, target) < 0.5
