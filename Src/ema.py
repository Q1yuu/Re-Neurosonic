import copy
import torch
import torch.nn as nn


class ModelEMA:
    """
    Exponential moving average of model parameters.
    """

    def __init__(self, model, decay=0.999):

        if not 0 <= decay < 1:
            raise ValueError("Invalid EMA decay")

        self.decay = decay

        self.model = copy.deepcopy(model)

        self.model.requires_grad_(False)
        self.model.eval()

    @torch.no_grad()
    def update(self, model):

        source_params = dict(
            model.named_parameters()
        )

        for name, ema_param in (
            self.model.named_parameters()
        ):

            source_param = source_params[name]

            ema_param.mul_(self.decay)

            ema_param.add_(
                source_param.detach(),
                alpha=1.0 - self.decay
            )

        source_buffers = dict(
            model.named_buffers()
        )

        for name, ema_buffer in (
            self.model.named_buffers()
        ):

            ema_buffer.copy_(
                source_buffers[name]
            )

    def state_dict(self):

        return {
            "decay": self.decay,
            "model": self.model.state_dict()
        }

    def load_state_dict(self, state):

        self.decay = state["decay"]

        self.model.load_state_dict(
            state["model"]
        )