import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def cosine_warmup(
    optimizer: Optimizer,
    num_training_steps: int,
    warmup_ratio: float = 0.05,
    num_cycles: float = 0.5,
    min_lr_ratio: float = 0.0,
) -> LambdaLR:
    """
    Linear warmup followed by cosine decay, as a `LambdaLR` over optimizer steps.

    The learning rate ramps linearly from 0 to the base LR over the first
    `warmup_ratio * num_training_steps` steps, then follows a cosine curve down to
    `min_lr_ratio * base_lr` at the end of training. Warmup stabilizes the early, high-LR
    phase (which otherwise causes divergence and dead-ReLU collapse in deep GNNs), and the
    decay lets runs settle into a minimum instead of oscillating at a constant LR.

    `num_training_steps` is injected by `BaseLightningModule.configure_optimizers` from
    `trainer.estimated_stepping_batches`, so it is correct for both full-batch node
    classification (one step per epoch) and mini-batched graph datasets.

    Args:
        optimizer: The optimizer to schedule.
        num_training_steps: Total number of optimizer steps over the whole fit.
        warmup_ratio: Fraction of training spent in linear warmup.
        num_cycles: Number of cosine half-cycles (0.5 = a single decay to the minimum).
        min_lr_ratio: Floor on the LR as a fraction of the base LR.
    """
    warmup_steps = max(1, int(warmup_ratio * num_training_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, num_training_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * 2.0 * num_cycles * progress))
        return max(min_lr_ratio, cosine)

    return LambdaLR(optimizer, lr_lambda)
