"""MCP unfolding and recurrent controller used by the image experiment."""
from __future__ import annotations
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

METHODS = ("apgnc_plus", "lstm_apgnc_plus")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(False)

def inverse_softplus(value):
    value = max(float(value), 1e-8)
    return math.log(math.expm1(value))

def inverse_sigmoid(value):
    value = min(max(float(value), 1e-6), 1.0 - 1e-6)
    return math.log(value / (1.0 - value))

def expand_parameter(value, batch_size):
    if value.ndim == 0:
        return value.expand(batch_size, 1)

    if value.ndim == 1:
        return value.reshape(-1, 1)

    return value

def mcp_parameters(raw_theta, raw_q, raw_gamma):
    theta = F.softplus(raw_theta) + 1e-8
    gamma = F.softplus(raw_gamma) + 1e-8

    q = (
        torch.sigmoid(raw_q)
        * (1.0 - 1e-4)
    )

    eta = q / (2.0 * theta)

    return theta, q, eta, gamma

def mcp_prox(u, theta, q):
    theta = expand_parameter(
        theta,
        u.shape[0],
    )

    q = expand_parameter(
        q,
        u.shape[0],
    ).clamp(
        min=1e-5,
        max=1.0 - 1e-5,
    )

    absolute = u.abs()
    upper = theta / q

    middle = (
        u.sign()
        * (absolute - theta)
        / (1.0 - q).clamp_min(1e-6)
    )

    return torch.where(
        absolute <= theta,
        torch.zeros_like(u),
        torch.where(
            absolute < upper,
            middle,
            u,
        ),
    )

def mcp_penalty(x, theta, q):
    theta = expand_parameter(
        theta,
        x.shape[0],
    )

    q = expand_parameter(
        q,
        x.shape[0],
    ).clamp(
        min=1e-5,
        max=1.0 - 1e-5,
    )

    eta = q / (
        2.0 * theta
    ).clamp_min(1e-8)

    upper = 1.0 / (
        2.0 * eta
    ).clamp_min(1e-8)

    low = (
        x.abs() - eta * x.square()
    )

    high = torch.ones_like(x) / (
        4.0 * eta
    ).clamp_min(1e-8)

    return torch.where(
        x.abs() <= upper,
        low,
        high,
    ).sum(dim=1)

def layer_objective(
    x,
    measurement,
    A,
    theta,
    q,
    gamma,
):
    batch_size = x.shape[0]

    theta = expand_parameter(
        theta,
        batch_size,
    )

    gamma = expand_parameter(
        gamma,
        batch_size,
    )

    residual = x @ A.T - measurement

    data_term = (
        0.5 * residual.square().sum(dim=1)
    )

    regularization = (
        (theta / gamma).squeeze(1)
        * mcp_penalty(x, theta, q)
    )

    return data_term + regularization

class LSTMParameterAdapter(nn.Module):
    """
    Per-sample recurrent controller.

    It reads the recovery state at every unfolded layer and outputs
    bounded offsets for theta, q=2*theta*eta and gamma.
    """

    def __init__(self, args):
        super().__init__()

        self.hidden_size = args.lstm_hidden
        self.cell = nn.LSTMCell(
            input_size=8,
            hidden_size=self.hidden_size,
        )

        self.head = nn.Linear(
            self.hidden_size,
            3,
        )

        self.reset_parameters()

    def reset_parameters(self):
        for name, parameter in self.cell.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.zeros_(parameter)

        # Zero output means the initial LSTM model exactly uses
        # the same parameters as baseline APGnc+.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features, state):
        hidden, cell = self.cell(
            features,
            state,
        )

        logits = self.head(hidden)

        offsets = (
            0.9
            * torch.tanh(
                logits / 1.5
            )
        )

        return offsets, (hidden, cell)

class RecoveryModel(nn.Module):
    def __init__(self, A, B, args, method):
        super().__init__()

        if method not in METHODS:
            raise ValueError(
                f"Unknown method: {method}"
            )

        if not 0.0 < args.beta_init <= 1.0:
            raise ValueError(
                "beta-init must be in (0, 1]."
            )

        if not 0.0 < args.beta_scale < 1.0:
            raise ValueError(
                "beta-scale must be in (0, 1)."
            )

        self.method = method
        self.layers = args.layers

        self.beta_init = args.beta_init
        self.beta_scale = args.beta_scale

        self.theta_adapt_scale = (
            args.theta_adapt_scale
        )
        self.q_adapt_scale = (
            args.q_adapt_scale
        )
        self.gamma_adapt_scale = (
            args.gamma_adapt_scale
        )

        self.register_buffer(
            "A",
            A.detach().clone(),
        )

        self.register_buffer(
            "B",
            B.detach().clone(),
        )

        self.raw_theta = nn.Parameter(
            torch.full(
                (args.layers,),
                inverse_softplus(
                    args.theta_init
                ),
            )
        )

        self.raw_q = nn.Parameter(
            torch.full(
                (args.layers,),
                inverse_sigmoid(
                    args.eta_ratio_init
                ),
            )
        )

        self.raw_gamma = nn.Parameter(
            torch.full(
                (args.layers,),
                inverse_softplus(
                    args.gamma_init
                ),
            )
        )

        if method == "lstm_apgnc_plus":
            self.lstm = LSTMParameterAdapter(
                args
            )
        else:
            self.lstm = None

    def base_parameters(self, layer):
        return mcp_parameters(
            self.raw_theta[layer],
            self.raw_q[layer],
            self.raw_gamma[layer],
        )

    def make_state_features(
        self,
        iterate,
        previous_iterate,
        residual,
        measurement,
        base_theta,
        adaptive_beta,
        layer,
    ):
        epsilon = 1e-8
        n = iterate.shape[1]

        residual_ratio = (
            residual.norm(
                dim=1,
                keepdim=True,
            )
            / measurement.norm(
                dim=1,
                keepdim=True,
            ).clamp_min(epsilon)
        )

        change_ratio = (
            (iterate - previous_iterate).norm(
                dim=1,
                keepdim=True,
            )
            / iterate.norm(
                dim=1,
                keepdim=True,
            ).clamp_min(epsilon)
        )

        l1_l2 = (
            iterate.abs()
            .sum(dim=1, keepdim=True)
            / (
                math.sqrt(n)
                * iterate.norm(
                    dim=1,
                    keepdim=True,
                ).clamp_min(epsilon)
            )
        ).clamp(
            min=0.0,
            max=1.0,
        )

        active_ratio = (
            iterate.abs() > base_theta
        ).float().mean(
            dim=1,
            keepdim=True,
        )

        rms = iterate.square().mean(
            dim=1,
            keepdim=True,
        ).sqrt().clamp_min(epsilon)

        mean_abs_ratio = (
            iterate.abs().mean(
                dim=1,
                keepdim=True,
            ) / rms
        ).clamp(
            min=0.0,
            max=2.0,
        )

        max_abs_ratio = (
            iterate.abs().amax(
                dim=1,
                keepdim=True,
            ) / rms
        ).clamp(
            min=0.0,
            max=20.0,
        ) / 20.0

        layer_feature = torch.full(
            (iterate.shape[0], 1),
            float(layer)
            / max(self.layers - 1, 1),
            device=iterate.device,
            dtype=iterate.dtype,
        )

        features = torch.cat(
            [
                torch.log1p(residual_ratio),
                torch.log1p(change_ratio),
                l1_l2,
                active_ratio,
                mean_abs_ratio,
                max_abs_ratio,
                adaptive_beta,
                layer_feature,
            ],
            dim=1,
        )

        # The recurrent controller receives state information but does
        # not create unstable high-order dependencies through states.
        return features.detach()

    def instance_parameters(
        self,
        layer,
        iterate,
        previous_iterate,
        residual,
        measurement,
        adaptive_beta,
        recurrent_state,
    ):
        (
            base_theta,
            base_q,
            base_eta,
            base_gamma,
        ) = self.base_parameters(layer)

        batch_size = iterate.shape[0]

        if self.lstm is None:
            theta = base_theta.expand(
                batch_size,
                1,
            )

            q = base_q.expand(
                batch_size,
                1,
            )

            eta = base_eta.expand(
                batch_size,
                1,
            )

            gamma = base_gamma.expand(
                batch_size,
                1,
            )

            offsets = torch.zeros(
                batch_size,
                3,
                device=iterate.device,
                dtype=iterate.dtype,
            )

            return (
                theta,
                q,
                eta,
                gamma,
                offsets,
                recurrent_state,
            )

        features = self.make_state_features(
            iterate=iterate,
            previous_iterate=previous_iterate,
            residual=residual,
            measurement=measurement,
            base_theta=base_theta,
            adaptive_beta=adaptive_beta,
            layer=layer,
        )

        offsets, recurrent_state = self.lstm(
            features,
            recurrent_state,
        )

        theta = (
            base_theta
            * torch.exp(
                self.theta_adapt_scale
                * offsets[:, 0:1]
            )
        )

        q = torch.sigmoid(
            torch.logit(
                base_q.clamp(
                    1e-5,
                    1.0 - 1e-5,
                )
            )
            + self.q_adapt_scale
            * offsets[:, 1:2]
        ).clamp(
            min=1e-5,
            max=1.0 - 1e-5,
        )

        gamma = (
            base_gamma
            * torch.exp(
                self.gamma_adapt_scale
                * offsets[:, 2:3]
            )
        )

        eta = q / (
            2.0 * theta
        ).clamp_min(1e-8)

        return (
            theta,
            q,
            eta,
            gamma,
            offsets,
            recurrent_state,
        )

    def forward(
        self,
        measurement,
        return_all=False,
        return_auxiliary=False,
    ):
        batch_size = measurement.shape[0]

        zero = torch.zeros(
            batch_size,
            self.A.shape[1],
            device=measurement.device,
            dtype=measurement.dtype,
        )

        iterate = zero
        previous_iterate = zero
        previous_proximal = zero

        adaptive_beta = torch.full(
            (batch_size, 1),
            self.beta_init,
            device=measurement.device,
            dtype=measurement.dtype,
        )

        if self.lstm is not None:
            hidden = torch.zeros(
                batch_size,
                self.lstm.hidden_size,
                device=measurement.device,
                dtype=measurement.dtype,
            )

            cell = torch.zeros_like(hidden)
            recurrent_state = (hidden, cell)
        else:
            recurrent_state = None

        outputs = []
        acceptance_history = []
        beta_history = []
        offset_history = []

        adaptation_regularizer = torch.zeros(
            (),
            device=measurement.device,
        )

        for layer in range(self.layers):
            residual = (
                iterate @ self.A.T
                - measurement
            )

            (
                theta,
                q,
                eta,
                gamma,
                offsets,
                recurrent_state,
            ) = self.instance_parameters(
                layer=layer,
                iterate=iterate,
                previous_iterate=previous_iterate,
                residual=residual,
                measurement=measurement,
                adaptive_beta=adaptive_beta,
                recurrent_state=recurrent_state,
            )

            proximal_input = (
                iterate
                - gamma * (residual @ self.B.T)
            )

            proximal = mcp_prox(
                proximal_input,
                theta,
                q,
            )

            current_beta = adaptive_beta

            extrapolated = (
                proximal
                + current_beta
                * (
                    proximal
                    - previous_proximal
                )
            )

            proximal_value = layer_objective(
                proximal,
                measurement,
                self.A,
                theta,
                q,
                gamma,
            )

            extrapolated_value = layer_objective(
                extrapolated,
                measurement,
                self.A,
                theta,
                q,
                gamma,
            )

            choose_proximal = (
                proximal_value
                <= extrapolated_value
            ).detach()

            accept_extrapolation = (
                ~choose_proximal
            )

            next_iterate = torch.where(
                choose_proximal.unsqueeze(1),
                proximal,
                extrapolated,
            )

            reduced_beta = (
                self.beta_scale
                * adaptive_beta
            )

            increased_beta = torch.clamp(
                adaptive_beta
                / self.beta_scale,
                max=1.0,
            )

            adaptive_beta = torch.where(
                choose_proximal.unsqueeze(1),
                reduced_beta,
                increased_beta,
            ).detach()

            outputs.append(proximal)
            acceptance_history.append(
                accept_extrapolation.float()
            )
            beta_history.append(
                current_beta.squeeze(1).detach()
            )
            offset_history.append(offsets)

            adaptation_regularizer = (
                adaptation_regularizer
                + offsets.square().mean()
            )

            previous_iterate = iterate
            previous_proximal = proximal
            iterate = next_iterate

        outputs = torch.stack(
            outputs,
            dim=1,
        )

        acceptances = torch.stack(
            acceptance_history,
            dim=1,
        )

        betas = torch.stack(
            beta_history,
            dim=1,
        )

        offsets = torch.stack(
            offset_history,
            dim=1,
        )

        adaptation_regularizer = (
            adaptation_regularizer
            / self.layers
        )

        if return_all and return_auxiliary:
            return (
                proximal,
                outputs,
                adaptation_regularizer,
                acceptances,
                betas,
                offsets,
            )

        if return_all:
            return proximal, outputs

        if return_auxiliary:
            return (
                proximal,
                adaptation_regularizer,
                acceptances,
                betas,
                offsets,
            )

        return proximal
