import torch

from graph_overparam.oversmoothing.metrics import effective_rank


def gradfix_init(module, batch, max_iter: int = 20, tol: float = 0.5) -> dict[str, float]:
    """
    Data-dependent initialization that balances the gradient norms of the message-passing
    layers before the first optimizer step. Repeats a forward/backward pass on `batch` and
    rescales the weights of every conv layer l by (||grad W_l|| / target)^(1/2), with the
    target the median of the per-layer gradient norms, until the gradient ratio
    g0 = log10(||grad W_1|| / ||grad W_L||) lies in [-tol, tol] (at most `max_iter` rescalings).
    Propagation, the graph and the strategy are unchanged.

    The exponent is (norm / target), not (target / norm): in a ReLU network every layer is
    positively homogeneous, so ||grad W_l|| scales inversely with the scale of W_l itself.
    Shrinking a layer with a large gradient therefore grows its gradient further, and the
    (target / norm) rule diverges (the log gradient ratios grow by 1.5x per step), while this
    rule halves them per step.

    A rescaling that makes a gradient norm non-finite or zero is undone and ends the loop
    (g0 stays NaN if that already holds at initialization). Returns the
    reached g0, the number of rescalings and the effective rank of the node embedding at step 0.
    """
    module.train()
    weights = [[p for p in conv.parameters() if p.dim() >= 2] for conv in module.network.convs]
    g0, previous = float("nan"), None

    for iteration in range(max_iter + 1):
        module.zero_grad()
        module.training_step(batch, 0)["loss"].backward()
        norms = torch.stack([torch.cat([p.grad.flatten() for p in ws]).norm() for ws in weights])

        if not (torch.isfinite(norms).all() and (norms > 0).all()):
            if previous is not None:  # undo the rescaling that broke the gradients
                with torch.no_grad():
                    for p, old in zip([p for ws in weights for p in ws], previous):
                        p.copy_(old)
                module.training_step(batch, 0)  # refresh node_embedding for the restored weights
                iteration -= 1
            break

        g0 = torch.log10(norms[0] / norms[-1]).item()
        if abs(g0) <= tol or iteration == max_iter:
            break

        previous = [p.detach().clone() for ws in weights for p in ws]
        target = norms.median()
        with torch.no_grad():
            for ws, norm in zip(weights, norms):
                for p in ws:
                    p.mul_((norm / target).sqrt())

    module.zero_grad()
    return {
        "gradfix/g0": g0,
        "gradfix/iterations": iteration,
        "gradfix/effective_rank": effective_rank(module.network.node_embedding).item(),
    }
