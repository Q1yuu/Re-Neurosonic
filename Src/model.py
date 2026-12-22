import torch
import torch.nn as nn


class VelocityMLP(nn.Module):

    def __init__(self, signal_dim, hidden_dim=128):
        super().__init__()

        self.signal_dim = signal_dim

        self.network = nn.Sequential(
            nn.Linear(signal_dim + 1, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, signal_dim)
        )

    def forward(self, xt, t):

        original_shape = xt.shape
        batch_size = xt.shape[0]

        # Flatten the input state
        xt_flat = xt.reshape(batch_size, -1)

        # Expand the time dimension
        t_expanded = t.unsqueeze(-1)

        # Time conditioning
        combined = torch.cat(
            (xt_flat, t_expanded),
            dim=-1
        )

        # Predict velocity
        v_pred = self.network(combined)

        # Restore original shape
        v_pred = v_pred.reshape(original_shape)

        return v_pred

class ConditionalVelocityMLP(nn.Module):

    def __init__(
        self,
        signal_dim,
        condition_dim,
        hidden_dim=128
    ):
        super().__init__()

        self.signal_dim = signal_dim
        self.condition_dim = condition_dim

        self.network = nn.Sequential(
            nn.Linear(
                signal_dim + 1 + condition_dim,
                hidden_dim
            ),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, signal_dim)
        )

    def forward(self, xt, t, condition):

        original_shape = xt.shape
        batch_size = xt.shape[0]

        xt_flat = xt.reshape(batch_size, -1)
        t_expanded = t.unsqueeze(-1)

        combined = torch.cat(
            (xt_flat, t_expanded, condition),
            dim=-1
        )

        v_pred = self.network(combined)

        return v_pred.reshape(original_shape)