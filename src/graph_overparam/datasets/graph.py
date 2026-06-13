import os

from dotenv import load_dotenv
from torch_geometric.data import Data, Dataset
from torch_geometric.datasets import LRGBDataset, Planetoid, WikipediaNetwork
from torch_geometric.transforms import NormalizeFeatures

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
