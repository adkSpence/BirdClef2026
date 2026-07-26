import copy

import torch


class ModelEMA:
    """
    Exponential Moving Average of model parameters.

    Maintains a shadow copy of the model's weights that follows the real
    weights via update(): shadow = decay * shadow + (1 - decay) * current.
    At eval/inference time you swap in the shadow weights, which are
    typically smoother and generalize better (especially on fine-grained
    tasks). Reliable +0.005-0.01 AUC for audio classification.

    Usage:
        ema = ModelEMA(model, decay=0.999)
        for epoch in ...:
            train_one_epoch(model, ...)
            ema.update(model)
        # use ema.model for evaluation / checkpointing
    """

    def __init__(self, model, decay=0.999):
        self.decay = decay
        # We just need a structurally identical model to hold shadow params.
        # A deep copy of the parameter tensors is cheaper and safer than
        # re-instantiating (which would need to know the arch + num_classes).
        self.model = copy.deepcopy(model)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        """
        Blend current model weights into the EMA shadow model.
        Call this AFTER each optimizer.step().
        """
        for ema_p, model_p in zip(self.model.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(model_p, alpha=1 - self.decay)

        # also copy buffers (BatchNorm running stats, etc.) -- these aren't
        # EMA-smoothed, they should just track the current model exactly.
        for ema_b, model_b in zip(self.model.buffers(), model.buffers()):
            ema_b.copy_(model_b)

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict)