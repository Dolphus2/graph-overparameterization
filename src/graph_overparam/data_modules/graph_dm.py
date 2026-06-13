import pytorch_lightning as pl
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader as PyGDataLoader

from graph_overparam.data_modules.base_dm import BaseDM


class GraphDM(BaseDM):
    """
    Data module for graph-level (inductive) datasets with predefined splits.
    Identical to `BaseDM`, but uses the torch_geometric DataLoader, which
    collates `Data` objects into a batched graph.
    """

    loader_cls = PyGDataLoader


class NodeDM(pl.LightningDataModule):
    """
    Data module for transductive node-level datasets consisting of a single graph
    (e.g. PubMed, Chameleon). Training, validation and testing run full-batch on the
    same graph; the lightning module selects nodes via the train/val/test masks.
    """

    def __init__(self, dataset: Dataset, num_workers: int = 0):
        super().__init__()
        self.trainset = self.valset = self.testset = dataset
        self.num_workers = num_workers

    def _dataloader(self):
        return PyGDataLoader(self.trainset, batch_size=1, shuffle=False, num_workers=self.num_workers)

    def train_dataloader(self):
        return self._dataloader()

    def val_dataloader(self):
        return self._dataloader()

    def test_dataloader(self):
        return self._dataloader()
