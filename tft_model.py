"""
Temporal Fusion Transformer baseline for multi-horizon CGM forecasting.

multimodel_architecture_compare.py excluded TFT from the architecture pass
with the note that it "needs static/known-future covariate handling". This
module supplies exactly that, so TFT can join the comparison.

TFT is the reference multi-horizon forecasting architecture and the closest
published competitor to the adaptive TCN/GRU/Transformer hybrid in this
repository, so it is the baseline a reviewer is most likely to ask for. It
shares two ideas with the hybrid - per-variable importance (variable selection
networks) and gating - but decodes every horizon from a single LSTM plus
attention backbone, rather than gating between branches with different
temporal inductive biases.

Known-future covariates
-----------------------
The only quantity genuinely known in advance is the clock. If the input
features include a circadian (sin, cos) pair, its value at each target time is
obtained by EXACT rotation of the pair observed at the prediction time:

    sin(theta + phi) = sin(theta) cos(phi) + cos(theta) sin(phi)
    cos(theta + phi) = cos(theta) cos(phi) - sin(theta) sin(phi)

with phi = 2 pi h / 1440 for a horizon of h minutes. No future glucose,
insulin, meal or activity information is used anywhere in this model.

Reference
---------
Lim et al., "Temporal Fusion Transformers for interpretable multi-horizon time
series forecasting", International Journal of Forecasting 37(4):1748-1764, 2021.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn

from research_config import HORIZONS_MIN

MINUTES_PER_DAY = 1440.0


class GatedLinearUnit(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.gate = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

    def forward(self, x):
        return torch.sigmoid(self.gate(x)) * self.value(x)


class GatedResidualNetwork(nn.Module):
    """The basic TFT block: ELU projection, GLU gate, residual, layer norm."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        output_dim: int | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        output_dim = output_dim or d_model

        self.fc1 = nn.Linear(input_dim, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.glu = GatedLinearUnit(d_model)
        self.project = (
            nn.Linear(d_model, output_dim)
            if d_model != output_dim
            else nn.Identity()
        )
        self.skip = (
            nn.Linear(input_dim, output_dim)
            if input_dim != output_dim
            else nn.Identity()
        )
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x):
        hidden = self.fc2(torch.nn.functional.elu(self.fc1(x)))
        gated = self.project(self.dropout(self.glu(hidden)))
        return self.norm(self.skip(x) + gated)


class VariableSelectionNetwork(nn.Module):
    """
    Softmax weighting over input variables at each time step.

    Returns the weighted embedding and the weights themselves, which are the
    interpretable per-variable importances TFT is known for.
    """

    def __init__(self, n_variables: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        if n_variables < 1:
            raise ValueError("n_variables must be >= 1")
        self.n_variables = n_variables
        self.embeddings = nn.ModuleList(
            [nn.Linear(1, d_model) for _ in range(n_variables)]
        )
        self.variable_grns = nn.ModuleList(
            [
                GatedResidualNetwork(d_model, d_model, d_model, dropout)
                for _ in range(n_variables)
            ]
        )
        self.weight_grn = GatedResidualNetwork(
            n_variables * d_model,
            d_model,
            n_variables,
            dropout,
        )

    def forward(self, x):
        # x: (batch, time, n_variables)
        embedded = torch.stack(
            [
                embedding(x[..., i: i + 1])
                for i, embedding in enumerate(self.embeddings)
            ],
            dim=-2,
        )  # (batch, time, n_variables, d_model)

        weights = torch.softmax(
            self.weight_grn(embedded.flatten(-2)),
            dim=-1,
        )  # (batch, time, n_variables)

        transformed = torch.stack(
            [
                grn(embedded[..., i, :])
                for i, grn in enumerate(self.variable_grns)
            ],
            dim=-2,
        )

        selected = (weights.unsqueeze(-1) * transformed).sum(dim=-2)
        return selected, weights


class InterpretableMultiHeadAttention(nn.Module):
    """TFT attention: per-head queries and keys, one shared value head."""

    def __init__(self, d_model: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if d_model % heads != 0:
            raise ValueError("d_model must be divisible by heads")
        self.heads = heads
        self.d_head = d_model // heads
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, self.d_head)
        self.out = nn.Linear(self.d_head, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value, mask):
        batch, n_query, _ = query.shape
        n_key = key_value.size(1)

        q = (
            self.query(query)
            .view(batch, n_query, self.heads, self.d_head)
            .transpose(1, 2)
        )
        k = (
            self.key(key_value)
            .view(batch, n_key, self.heads, self.d_head)
            .transpose(1, 2)
        )
        v = self.value(key_value).unsqueeze(1)

        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)
        scores = scores + mask
        attention = self.dropout(torch.softmax(scores, dim=-1))

        context = (attention @ v).mean(dim=1)
        return self.out(context), attention.mean(dim=1)


class TemporalFusionTransformer(nn.Module):
    """
    Multi-horizon TFT returning predictions of shape (batch, n_horizons),
    matching the convention of the other models in this repository.

    Parameters
    ----------
    input_dim:
        Number of input features per time step.
    time_feature_idx:
        Indices (sin, cos) of the circadian pair inside the feature vector.
        When given, the time of day at each target time is supplied to the
        decoder as a known-future covariate. When None, the decoder is driven
        by the horizon embedding alone.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        heads: int = 4,
        dropout: float = 0.1,
        horizons: Sequence[int] = HORIZONS_MIN,
        time_feature_idx: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.horizons = tuple(horizons)
        self.n_horizons = len(self.horizons)
        self.d_model = d_model
        self.time_feature_idx = time_feature_idx

        self.past_selection = VariableSelectionNetwork(
            input_dim,
            d_model,
            dropout,
        )

        n_future_variables = 2 if time_feature_idx is not None else 1
        self.future_selection = VariableSelectionNetwork(
            n_future_variables,
            d_model,
            dropout,
        )

        self.horizon_embedding = nn.Embedding(self.n_horizons, d_model)

        self.encoder = nn.LSTM(d_model, d_model, batch_first=True)
        self.decoder = nn.LSTM(d_model, d_model, batch_first=True)
        self.lstm_gate = GatedLinearUnit(d_model)
        self.lstm_norm = nn.LayerNorm(d_model)

        self.enrichment = GatedResidualNetwork(
            d_model,
            d_model,
            d_model,
            dropout,
        )
        self.attention = InterpretableMultiHeadAttention(
            d_model,
            heads,
            dropout,
        )
        self.attention_gate = GatedLinearUnit(d_model)
        self.attention_norm = nn.LayerNorm(d_model)

        self.position_wise = GatedResidualNetwork(
            d_model,
            d_model,
            d_model,
            dropout,
        )
        self.output_gate = GatedLinearUnit(d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def future_covariates(self, x):
        """Time of day at each target time, by exact rotation."""
        batch = x.size(0)

        if self.time_feature_idx is None:
            return x.new_zeros(batch, self.n_horizons, 1)

        sin_idx, cos_idx = self.time_feature_idx
        sin_now = x[:, -1, sin_idx].unsqueeze(1)
        cos_now = x[:, -1, cos_idx].unsqueeze(1)

        phi = torch.tensor(
            [
                2.0 * math.pi * h / MINUTES_PER_DAY
                for h in self.horizons
            ],
            device=x.device,
            dtype=x.dtype,
        ).unsqueeze(0)

        sin_phi = torch.sin(phi)
        cos_phi = torch.cos(phi)

        return torch.stack(
            [
                sin_now * cos_phi + cos_now * sin_phi,
                cos_now * cos_phi - sin_now * sin_phi,
            ],
            dim=-1,
        )

    def forward(self, x, return_weights: bool = False):
        batch, lookback, _ = x.shape

        past, past_weights = self.past_selection(x)
        future, _ = self.future_selection(self.future_covariates(x))

        horizon_index = torch.arange(self.n_horizons, device=x.device)
        future = future + self.horizon_embedding(horizon_index).unsqueeze(0)

        encoded, state = self.encoder(past)
        decoded, _ = self.decoder(future, state)

        sequence_input = torch.cat([past, future], dim=1)
        sequence = self.lstm_norm(
            self.lstm_gate(torch.cat([encoded, decoded], dim=1))
            + sequence_input
        )

        enriched = self.enrichment(sequence)

        total_length = lookback + self.n_horizons
        causal = torch.triu(
            torch.full(
                (total_length, total_length),
                float("-inf"),
                device=x.device,
                dtype=x.dtype,
            ),
            diagonal=1,
        )
        mask = causal[lookback:, :].unsqueeze(0).unsqueeze(0)

        attended, attention_weights = self.attention(
            enriched[:, lookback:],
            enriched,
            mask,
        )

        hidden = self.attention_norm(
            self.attention_gate(attended) + enriched[:, lookback:]
        )
        hidden = self.output_norm(
            self.output_gate(self.position_wise(hidden))
            + sequence[:, lookback:]
        )

        prediction = self.head(hidden).squeeze(-1)

        if return_weights:
            return prediction, past_weights.mean(dim=1), attention_weights
        return prediction


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
