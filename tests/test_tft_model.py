"""Tests for the Temporal Fusion Transformer baseline."""

import math

import torch

from research_config import HORIZONS_MIN
from tft_model import TemporalFusionTransformer, count_parameters

LOOKBACK = 24
INPUT_DIM = 8
TIME_IDX = (6, 7)


def build(**kwargs):
    torch.manual_seed(0)
    return TemporalFusionTransformer(
        input_dim=INPUT_DIM,
        d_model=32,
        heads=4,
        time_feature_idx=TIME_IDX,
        **kwargs,
    )


def test_output_shape_matches_horizon_count():
    model = build()
    out = model(torch.randn(5, LOOKBACK, INPUT_DIM))
    assert out.shape == (5, len(HORIZONS_MIN))
    assert torch.isfinite(out).all()


def test_gradients_reach_every_parameter():
    model = build()
    model(torch.randn(4, LOOKBACK, INPUT_DIM)).sum().backward()
    missing = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    assert missing == [], f"no gradient for: {missing}"


def test_variable_selection_weights_form_a_distribution():
    model = build()
    _, weights, _ = model(
        torch.randn(4, LOOKBACK, INPUT_DIM),
        return_weights=True,
    )
    assert weights.shape == (4, INPUT_DIM)
    assert torch.allclose(weights.sum(-1), torch.ones(4), atol=1e-5)
    assert (weights >= 0).all()


def test_future_time_of_day_is_computed_exactly():
    """The known-future covariate must be the true clock time at each target."""
    model = build()
    minutes_now = 8 * 60
    x = torch.randn(3, LOOKBACK, INPUT_DIM)
    x[:, -1, TIME_IDX[0]] = math.sin(2 * math.pi * minutes_now / 1440)
    x[:, -1, TIME_IDX[1]] = math.cos(2 * math.pi * minutes_now / 1440)

    future = model.future_covariates(x)
    assert future.shape == (3, len(HORIZONS_MIN), 2)

    for j, horizon in enumerate(HORIZONS_MIN):
        expected_angle = 2 * math.pi * (minutes_now + horizon) / 1440
        assert abs(float(future[0, j, 0]) - math.sin(expected_angle)) < 1e-5
        assert abs(float(future[0, j, 1]) - math.cos(expected_angle)) < 1e-5


def test_no_future_information_leaks_from_the_inputs():
    """
    Only the LAST time step feeds the known-future covariates, and only through
    the circadian pair. Changing any other input must leave them untouched.
    """
    model = build()
    x = torch.randn(2, LOOKBACK, INPUT_DIM)
    before = model.future_covariates(x)

    perturbed = x.clone()
    perturbed[:, :-1, :] = torch.randn_like(perturbed[:, :-1, :])
    for i in range(INPUT_DIM):
        if i not in TIME_IDX:
            perturbed[:, -1, i] = torch.randn_like(perturbed[:, -1, i])

    assert torch.allclose(before, model.future_covariates(perturbed), atol=1e-6)


def test_decoder_attention_is_causal():
    """A decoder step must not attend to a later decoder step."""
    model = build().eval()
    with torch.no_grad():
        _, _, attention = model(
            torch.randn(2, LOOKBACK, INPUT_DIM),
            return_weights=True,
        )
    n_horizons = len(HORIZONS_MIN)
    assert attention.shape == (2, n_horizons, LOOKBACK + n_horizons)
    future_block = attention[:, :, LOOKBACK:]
    for j in range(n_horizons - 1):          # the last step has nothing after it
        later = future_block[:, j, j + 1:]
        assert later.numel() > 0
        assert later.abs().max() < 1e-6


def test_model_works_without_a_circadian_pair():
    torch.manual_seed(0)
    model = TemporalFusionTransformer(
        input_dim=INPUT_DIM,
        d_model=32,
        time_feature_idx=None,
    )
    out = model(torch.randn(3, LOOKBACK, INPUT_DIM))
    assert out.shape == (3, len(HORIZONS_MIN))


def test_respects_a_custom_horizon_list():
    torch.manual_seed(0)
    model = TemporalFusionTransformer(
        input_dim=INPUT_DIM,
        d_model=32,
        horizons=(30, 60),
        time_feature_idx=TIME_IDX,
    )
    assert model(torch.randn(2, LOOKBACK, INPUT_DIM)).shape == (2, 2)


def test_parameter_count_is_reported():
    assert count_parameters(build()) > 0


def test_model_can_fit_a_simple_signal():
    """Guards against a model that runs but cannot learn."""
    torch.manual_seed(0)
    model = build()
    x = torch.randn(64, LOOKBACK, INPUT_DIM)
    target = x[:, -1, 0:1] * torch.linspace(1.0, 2.0, len(HORIZONS_MIN))

    optimiser = torch.optim.Adam(model.parameters(), lr=5e-3)
    first = last = None
    for _ in range(80):
        optimiser.zero_grad()
        loss = ((model(x) - target) ** 2).mean()
        loss.backward()
        optimiser.step()
        first = float(loss) if first is None else first
        last = float(loss)

    assert last < 0.5 * first, f"loss did not fall: {first:.4f} -> {last:.4f}"
