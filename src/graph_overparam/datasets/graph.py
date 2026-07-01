import os

import torch
from dotenv import load_dotenv
from torch_geometric.data import Data, Dataset, InMemoryDataset
from torch_geometric.datasets import HeterophilousGraphDataset, LRGBDataset, Planetoid, WikipediaNetwork
from torch_geometric.transforms import NormalizeFeatures, ToUndirected

load_dotenv()


def data_root() -> str:
    """Root directory for downloaded datasets, taken from the `DATA_PATH` env variable."""
    return os.getenv("DATA_PATH", "data")


class SelectMaskSplit:
    """
    Transform that selects a single train/val/test split from datasets that ship
    multiple splits as 2D masks of shape [num_nodes, num_splits] (e.g. the
    geom-gcn splits of WikipediaNetwork).
    """

    def __init__(self, split_idx: int = 0):
        self.split_idx = split_idx

    def __call__(self, data: Data) -> Data:
        for key in ("train_mask", "val_mask", "test_mask"):
            mask = getattr(data, key, None)
            if mask is not None and mask.dim() == 2:
                setattr(data, key, mask[:, self.split_idx])
        return data


def pubmed(normalize_features: bool = True) -> Dataset:
    """
    The PubMed citation network (transductive node classification).
    19,717 nodes, 500 features, 3 classes. Comes with train/val/test node masks.
    """
    transform = NormalizeFeatures() if normalize_features else None
    return Planetoid(root=data_root(), name="PubMed", transform=transform)


def chameleon(split_idx: int = 0) -> Dataset:
    """
    The Chameleon Wikipedia page network (transductive node classification).
    2,277 nodes, 2,325 features, 5 classes. The geom-gcn preprocessing provides
    10 train/val/test splits; `split_idx` selects one of them.
    """
    return WikipediaNetwork(
        root=data_root(),
        name="chameleon",
        geom_gcn_preprocess=True,
        transform=SelectMaskSplit(split_idx),
    )


def lrgb(name: str, split: str = "train") -> Dataset:
    """
    A split of one of the Long Range Graph Benchmark datasets:
    "Peptides-func" (graph multilabel classification, 10 classes),
    "Peptides-struct" (graph regression, 11 targets),
    "PascalVOC-SP" (node classification on superpixel graphs, 21 classes),
    "COCO-SP" (node classification on superpixel graphs, 81 classes).
    """
    return LRGBDataset(root=data_root(), name=name, split=split)


def roman_empire(split_idx: int = 0) -> Dataset:
    """
    Roman-empire heterophilous node classification (Platonov et al., 2023).
    22,662 nodes, 300 features, 18 classes. Ships 10 train/val/test mask splits.
    """
    return HeterophilousGraphDataset(root=data_root(), name="Roman-empire", transform=SelectMaskSplit(split_idx))


def amazon_ratings(split_idx: int = 0) -> Dataset:
    """
    Amazon-ratings heterophilous node classification (Platonov et al., 2023).
    24,492 nodes, 300 features, 5 classes. Ships 10 train/val/test mask splits.
    """
    return HeterophilousGraphDataset(root=data_root(), name="Amazon-ratings", transform=SelectMaskSplit(split_idx))


class _FilteredHeterophilousDataset(HeterophilousGraphDataset):
    """
    The filtered (duplicate-free) Wikipedia graphs from Platonov et al. (2023). These live in
    the same yandex-research/heterophilous-graphs data directory and share the exact download /
    processing of `HeterophilousGraphDataset`; only its internal name allowlist excludes them,
    so this subclass relaxes that check.
    """

    def __init__(self, root, name, transform=None, pre_transform=None, force_reload=False):
        self.name = name.lower().replace("-", "_")
        assert self.name in ("chameleon_filtered", "squirrel_filtered")
        InMemoryDataset.__init__(self, root, transform, pre_transform, force_reload=force_reload)
        self.load(self.processed_paths[0])


def chameleon_filtered(split_idx: int = 0) -> Dataset:
    """
    Chameleon-filtered node classification (Platonov et al., 2023): the Chameleon graph with the
    duplicate nodes removed. 890 nodes, 2,325 features, 5 classes. Ships 10 mask splits.
    """
    return _FilteredHeterophilousDataset(
        root=data_root(), name="chameleon_filtered", transform=SelectMaskSplit(split_idx)
    )


def _ogb_safe_globals() -> list:
    """
    W&B/OGB cache PyG `Data` objects that reference these classes. PyTorch >= 2.6 defaults
    `torch.load(weights_only=True)`, which rejects them, so they must be allowlisted around
    the OGB dataset load (see `_load_ogb`).
    """
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage

    return [DataEdgeAttr, DataTensorAttr, GlobalStorage]


def set_split_masks(data: Data, split: dict) -> Data:
    """
    Attach boolean train/val/test masks to `data` from an OGB-style split-index dict
    (keys "train"/"valid"/"test" holding node-index tensors).
    """
    for key, mask_name in (("train", "train_mask"), ("valid", "val_mask"), ("test", "test_mask")):
        mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        mask[split[key]] = True
        setattr(data, mask_name, mask)
    return data


def ogbn_arxiv() -> list[Data]:
    """
    ogbn-arxiv citation network (OGB node property prediction).
    169,343 nodes, 128 features, 40 classes. The directed graph is made undirected, the
    label column is flattened, and the fixed OGB split is converted to boolean node masks.
    """
    from ogb.nodeproppred import PygNodePropPredDataset

    with torch.serialization.safe_globals(_ogb_safe_globals()):
        dataset = PygNodePropPredDataset(name="ogbn-arxiv", root=data_root())
    data = ToUndirected()(dataset[0])
    data.y = data.y.view(-1)
    set_split_masks(data, dataset.get_idx_split())
    return [data]


def ogbg_molhiv(split: str = "train") -> Dataset:
    """
    A split of ogbg-molhiv (OGB graph property prediction): binary molecular property
    prediction over ~41k molecules with 9 integer atom features per node. `split` is one of
    "train"/"val"/"test"; the returned dataset is the corresponding OGB split subset.
    """
    from ogb.graphproppred import PygGraphPropPredDataset

    with torch.serialization.safe_globals(_ogb_safe_globals()):
        dataset = PygGraphPropPredDataset(name="ogbg-molhiv", root=data_root())
    key = {"train": "train", "val": "valid", "test": "test"}[split]
    return dataset[dataset.get_idx_split()[key]]
