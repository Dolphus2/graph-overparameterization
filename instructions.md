# Overparameterization of Graph models and oversmoothing mitigration strategies.

## Tasks
Using the structure of the current Pytorch Lightning Hydra template, implement a ML pipeline for training and evaluating overparameterized graph models. Use existing frameworks, in this case pytorch lightning, pytorch geometric and hydra, and leverage these to avoid writing a lot of code.

The research project will use 2 main graph datasets: PubMed for graph classification and Chameleon for node classification.
For initial proof of concept experiments it will use the smaller graph datasets: Peptides-func, Peptides-struct, PascalVOC-SP, COCO-SP

The experiments will performed using 3 different model architectures and 5 different oversmoothing mitigation strategies.
Architectures: GNN, GCN, GAT
Oversmoothing mitigation strategies: Batch normalization, Residual skip connections, U-Net style skip connection that connect layers and different depths, Jumping knowledge connections, and Signed Graphs and Structural Balanced Propagation (SBP).
Experiments will also vary the depth of the graph models.


Implement the following:

Implement the datasets in /datasets in so far as they are importable from torch_geometric.

Implement the graph model architectures as lightning modules modules in the lightning_modules folder leveraging torch_geometric. It is fine if they are essentially wrappers.
However, they should be implemented in such a way to support the oversmothing mitigation strategies.
Ideally, specialized code concerning the oversmothing mitigation strategies goes in a specialized file or folder depending on the scope.
Implement the SBP oversmothing mitigation strategy last and only implement it in so far as it is simple and low risk.

Plots:
Main results plot:
architecture by dataset grid of plots.
Each plot shows predictive Accuarcy vs Depth with a
Line for each oversmothing mitigation strategy.

Appendix training plot:
Show 0 training error: interpoloation. Simply showing that interpolation is possible on graph neural networks is a valuable result.
