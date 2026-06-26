import pytest
import torch
from torch_geometric.data import Data

from graph_overparam.lightning_modules import NodeClassificationModule
from graph_overparam.networks import SheafNetwork
from graph_overparam.networks.sheaf import RESTRICTION_TYPES

IN_CHANNELS = 8
NUM_CLASSES = 3


def make_node_graph(num_nodes: int = 20) -> Data:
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


@pytest.mark.parametrize("restriction", list(RESTRICTION_TYPES))
@pytest.mark.parametrize("stalk_dim", [1, 2, 4])
def test_sheaf_network_forward_backward(restriction, stalk_dim):
    data = make_node_graph()
    network = SheafNetwork(
        in_channels=IN_CHANNELS,
        out_channels=NUM_CLASSES,
        hidden_channels=8,
        stalk_dim=stalk_dim,
        num_layers=3,
        restriction=restriction,
    )
    out = network(data)
    assert out.shape == (data.num_nodes, NUM_CLASSES)
    out.sum().backward()
    # sheaf learner, stalk mix and channel mix all receive gradients
    assert network.sheaf_learners[0].weight.grad is not None
    assert network.stalk_mix[0].grad is not None
    assert network.channel_mix[0].grad is not None


def test_sheaf_network_exposes_node_embedding():
    data = make_node_graph()
    network = SheafNetwork(IN_CHANNELS, NUM_CLASSES, hidden_channels=8, stalk_dim=2, num_layers=2)
    network(data)
    assert network.node_embedding is not None
    assert network.node_embedding.shape == (data.num_nodes, 2 * 8)


def test_sheaf_network_runs_under_autocast():
    """eigh has no bf16 kernel; the network forces fp32 internally, so autocast must be safe."""
    data = make_node_graph()
    network = SheafNetwork(IN_CHANNELS, NUM_CLASSES, hidden_channels=8, stalk_dim=2, num_layers=2)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = network(data)
    assert torch.isfinite(out).all()


def test_inv_sqrt_handles_repeated_eigenvalues():
    """
    Orthogonal restriction maps give a deg(v)*I normalizer (repeated eigenvalues), which
    breaks CUDA eigh. The Newton-Schulz inverse-sqrt must handle it: inv@M@inv == I.
    """
    network = SheafNetwork(IN_CHANNELS, NUM_CLASSES, hidden_channels=4, stalk_dim=3, num_layers=1)
    scaled_identity = torch.arange(1, 6).float().view(5, 1, 1) * torch.eye(3)
    inv = network._inv_sqrt(scaled_identity)
    reconstructed = inv @ scaled_identity @ inv
    assert torch.allclose(reconstructed, torch.eye(3).expand(5, 3, 3), atol=1e-4)


def test_sheaf_network_drives_node_module():
    data = make_node_graph()
    network = SheafNetwork(IN_CHANNELS, NUM_CLASSES, hidden_channels=8, stalk_dim=2, num_layers=2)
    module = NodeClassificationModule(network=network)
    output = module.training_step(data, 0)
    assert output["loss"].requires_grad
    assert 0.0 <= output["loss_output"]["acc"] <= 1.0
