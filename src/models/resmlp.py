import torch
from torch import nn


class ResidualMLP(nn.Module):
    '''
    Compact residual MLP for continuous regression or logit prediction.
    Residual MLP for low-dimensional feature vectors evaluated in batches (N, F).
    '''

    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        h = h + self.res_block(h)
        return self.head(h)