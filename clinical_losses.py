"""
Clinically informed objectives for multi-horizon CGM forecasting.

Two ideas, usable separately or together:

1. Risk weighting.
   Mean squared error treats a 20 mg/dL error at 80 mg/dL and at 250 mg/dL
   alike, although only the first is likely to change what a patient does.
   Each residual is weighted by the Kovatchev blood-glucose risk of the
   REFERENCE value, so errors in the hypo- and hyperglycaemic ranges cost
   more. Weighting by the reference (never the prediction) keeps the weight
   independent of the model's own output, so the model cannot lower its loss
   by predicting into a low-weight region.

2. Trajectory-shape (lag) term.
   A model trained on pointwise error alone is rewarded for tracking the last
   observed value, which shows up as prediction lag: the forecast reproduces
   the reference curve shifted later in time. This term penalises the error in
   the predicted CHANGE between consecutive horizons, so a flat "copy the
   present" forecast is penalised even when its pointwise error is moderate.
   It is measured by time_lag_minutes() in clinical_metrics.py.

Both terms operate on STANDARDISED predictions, with the scaler's mean and
standard deviation supplied so the risk weight can be computed in mg/dL.

References
----------
Kovatchev et al., "Symmetrization of the blood glucose measurement scale and
its applications", Diabetes Care 20(11):1655-1658, 1997.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

# Risk at the clinical thresholds. The Kovatchev transform is symmetric by
# construction, so r(70) == r(180) to within rounding; this value normalises
# the weight so that a threshold-level error has weight 1 + gamma.
RISK_AT_THRESHOLD = 7.75


def kovatchev_risk(glucose_mgdl: torch.Tensor) -> torch.Tensor:
    """
    Kovatchev blood-glucose risk. Minimum at about 112.5 mg/dL, rising
    steeply towards hypoglycaemia and more slowly towards hyperglycaemia.
    """
    g = glucose_mgdl.clamp(20.0, 600.0)
    f = 1.509 * (torch.log(g) ** 1.084 - 5.381)
    return 10.0 * f ** 2


def risk_weights(
    reference_mgdl: torch.Tensor,
    gamma: float = 1.0,
    max_weight: float = 4.0,
) -> torch.Tensor:
    """Per-sample loss weight in [1, 1 + gamma * max_weight]."""
    r = kovatchev_risk(reference_mgdl) / RISK_AT_THRESHOLD
    return 1.0 + gamma * r.clamp(max=max_weight)


@dataclass
class ClinicalLossConfig:
    """
    Switches for the ablation study.

    risk_gamma = 0 and shape_lambda = 0 reduces exactly to the plain
    (masked) Huber or MSE loss, which is the control condition.
    """

    risk_gamma: float = 1.0
    shape_lambda: float = 0.5
    huber_delta: float = 0.5
    max_weight: float = 4.0
    use_huber: bool = True


class ClinicalMultiHorizonLoss(torch.nn.Module):
    """
    Loss for predictions of shape (batch, n_horizons) in standardised units.

    Parameters
    ----------
    target_mean, target_std:
        Statistics used to standardise the glucose target, so that the risk
        weight can be evaluated in mg/dL. Taken from the TRAINING split only.
    """

    def __init__(
        self,
        target_mean: float,
        target_std: float,
        config: ClinicalLossConfig | None = None,
    ):
        super().__init__()
        if target_std <= 0:
            raise ValueError("target_std must be positive.")
        self.target_mean = float(target_mean)
        self.target_std = float(target_std)
        self.config = config or ClinicalLossConfig()

    def pointwise(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        denominator = mask.sum().clamp_min(1.0)

        if cfg.use_huber:
            elementwise = F.huber_loss(
                prediction,
                target,
                reduction="none",
                delta=cfg.huber_delta,
            )
        else:
            elementwise = (prediction - target) ** 2

        if cfg.risk_gamma > 0:
            reference_mgdl = target * self.target_std + self.target_mean
            weight = risk_weights(
                reference_mgdl,
                gamma=cfg.risk_gamma,
                max_weight=cfg.max_weight,
            )
            elementwise = elementwise * weight

        return (elementwise * mask).sum() / denominator

    def shape(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        last_observed: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Squared error of the predicted change between consecutive horizons.

        last_observed is the standardised glucose at the prediction time. When
        given, the first difference is measured from it, so the term also
        constrains the initial slope of the forecast, which is where lag
        originates.
        """
        if prediction.size(1) < 2 and last_observed is None:
            return prediction.new_zeros(())

        if last_observed is not None:
            anchor = last_observed.reshape(-1, 1)
            prediction = torch.cat([anchor, prediction], dim=1)
            target = torch.cat([anchor, target], dim=1)
            mask = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)

        predicted_change = prediction[:, 1:] - prediction[:, :-1]
        reference_change = target[:, 1:] - target[:, :-1]

        # A difference is usable only when both of its endpoints are observed.
        pair_mask = mask[:, 1:] * mask[:, :-1]

        squared = (predicted_change - reference_change) ** 2
        return (squared * pair_mask).sum() / pair_mask.sum().clamp_min(1.0)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        last_observed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(target)
        mask = mask.to(prediction.dtype)

        total = self.pointwise(prediction, target, mask)

        if self.config.shape_lambda > 0:
            total = total + self.config.shape_lambda * self.shape(
                prediction,
                target,
                mask,
                last_observed,
            )

        return total


# Named configurations for the ablation table.
ABLATION_CONFIGS = {
    "clinical_full": ClinicalLossConfig(),
    "no_shape_term": ClinicalLossConfig(shape_lambda=0.0),
    "no_risk_weight": ClinicalLossConfig(risk_gamma=0.0),
    "plain_huber": ClinicalLossConfig(risk_gamma=0.0, shape_lambda=0.0),
    "plain_mse": ClinicalLossConfig(
        risk_gamma=0.0,
        shape_lambda=0.0,
        use_huber=False,
    ),
}
