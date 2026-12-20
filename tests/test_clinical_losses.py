"""Tests for the clinically informed multi-horizon objectives."""

import torch

from clinical_losses import (
    ABLATION_CONFIGS,
    ClinicalLossConfig,
    ClinicalMultiHorizonLoss,
    kovatchev_risk,
    risk_weights,
)

MEAN, STD = 150.0, 50.0


def make(config=None):
    return ClinicalMultiHorizonLoss(MEAN, STD, config)


def to_standard(mgdl):
    return (torch.tensor(mgdl) - MEAN) / STD


def test_risk_is_minimal_in_the_euglycaemic_range():
    risk = kovatchev_risk(torch.tensor([112.5, 70.0, 180.0, 40.0, 350.0]))
    assert float(risk[0]) < 0.1
    assert float(risk[1]) > 7.0
    assert float(risk[2]) > 7.0
    assert float(risk[3]) > float(risk[1])
    assert float(risk[4]) > float(risk[2])


def test_risk_is_symmetric_at_the_clinical_thresholds():
    risk = kovatchev_risk(torch.tensor([70.0, 180.0]))
    assert abs(float(risk[0]) - float(risk[1])) < 0.1


def test_hypoglycaemia_is_weighted_above_euglycaemia():
    weights = risk_weights(torch.tensor([60.0, 120.0, 250.0]), gamma=1.0)
    assert float(weights[0]) > float(weights[1])
    assert float(weights[2]) > float(weights[1])
    assert float(weights.min()) >= 1.0


def test_weights_are_bounded():
    weights = risk_weights(torch.tensor([20.0, 600.0]), gamma=1.0, max_weight=4.0)
    assert float(weights.max()) <= 5.0


def test_perfect_forecast_has_zero_loss():
    loss = make()
    target = to_standard([[100.0, 120.0, 140.0]])
    assert float(loss(target.clone(), target)) < 1e-9


def test_plain_configuration_reduces_to_unweighted_error():
    """With both terms off, the loss must equal a plain masked MSE."""
    loss = make(ABLATION_CONFIGS["plain_mse"])
    prediction = torch.tensor([[0.2, -0.3, 0.5]])
    target = torch.tensor([[0.0, 0.0, 0.0]])
    expected = float(((prediction - target) ** 2).mean())
    assert abs(float(loss(prediction, target)) - expected) < 1e-6


def test_risk_weighting_penalises_a_hypoglycaemic_error_more():
    """The same absolute error costs more when the reference is low."""
    loss = make(ClinicalLossConfig(shape_lambda=0.0))
    error = 0.4

    low = to_standard([[60.0]])
    high = to_standard([[150.0]])

    low_loss = float(loss(low + error, low))
    high_loss = float(loss(high + error, high))
    assert low_loss > high_loss


def test_shape_term_penalises_a_lagging_forecast():
    """
    A forecast that repeats the current value has a flat trajectory. Against a
    rising reference it must cost more under the shape term than a forecast
    that follows the rise, even when both have a similar pointwise error.
    """
    config = ClinicalLossConfig(risk_gamma=0.0, shape_lambda=1.0)
    loss = make(config)

    last_observed = to_standard([100.0])
    rising = to_standard([[120.0, 140.0, 160.0]])
    flat = to_standard([[100.0, 100.0, 100.0]])

    # A forecast that follows the shape but sits 20 mg/dL low.
    following = to_standard([[100.0, 120.0, 140.0]])

    flat_loss = float(loss(flat, rising, last_observed=last_observed))
    following_loss = float(loss(following, rising, last_observed=last_observed))
    assert following_loss < flat_loss


def test_shape_term_can_be_switched_off():
    """Hold the risk weighting fixed so only the shape term differs."""
    flat = torch.zeros(1, 3)
    rising = torch.tensor([[0.4, 0.8, 1.2]])

    with_shape = float(
        make(ClinicalLossConfig(risk_gamma=0.0, shape_lambda=1.0))(flat, rising)
    )
    without_shape = float(
        make(ClinicalLossConfig(risk_gamma=0.0, shape_lambda=0.0))(flat, rising)
    )
    assert with_shape > without_shape

    # And the named ablation config really does disable it.
    assert ABLATION_CONFIGS["no_shape_term"].shape_lambda == 0.0
    assert ABLATION_CONFIGS["clinical_full"].shape_lambda > 0.0


def test_mask_excludes_missing_targets():
    """A masked target must not influence the loss at all."""
    loss = make(ClinicalLossConfig(shape_lambda=0.0))
    prediction = torch.tensor([[0.1, 0.2, 0.3]])
    target = torch.tensor([[0.1, 0.2, 0.3]])
    mask = torch.tensor([[1.0, 1.0, 0.0]])

    corrupted = target.clone()
    corrupted[0, 2] = 99.0
    assert float(loss(prediction, corrupted, mask)) < 1e-9


def test_gradients_flow():
    loss = make()
    prediction = torch.zeros(4, 6, requires_grad=True)
    target = torch.randn(4, 6)
    loss(prediction, target).backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_every_ablation_configuration_runs():
    prediction = torch.randn(4, 6)
    target = torch.randn(4, 6)
    for name, config in ABLATION_CONFIGS.items():
        value = float(make(config)(prediction, target))
        assert value >= 0.0, name
        assert value == value, name          # not NaN


def test_rejects_a_non_positive_scale():
    try:
        ClinicalMultiHorizonLoss(100.0, 0.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError for target_std = 0")
