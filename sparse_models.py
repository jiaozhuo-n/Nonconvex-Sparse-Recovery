"""ALePOM and Proposed: original image-checkpoint forward equations."""
from __future__ import annotations
import math
import torch
import recovery_model as core
METHOD_CONFIGS = {
    "alepom": {"use_momentum": False, "use_lstm": False},
    "proposed": {"use_momentum": True, "use_lstm": True},
}

class PaperRecoveryModel(core.RecoveryModel):
    """
    Unified model used for the complete 2x2 ablation:

                    No LSTM       LSTM
        no APGnc+   ALePOM        LSTM-ALePOM
        APGnc+      APGnc+        Proposed

    The underlying MCP parameterization, analytical matrix,
    LSTM features, and loss functions are inherited from the
    original implementation.
    """

    def __init__(
        self,
        A,
        B,
        args,
        method,
    ):
        if method not in METHOD_CONFIGS:
            raise ValueError(
                f"Unknown paper method: {method}"
            )

        config = METHOD_CONFIGS[method]

        # The original base class only distinguishes whether
        # an LSTM is constructed. We use its LSTM model when
        # required and override the momentum behavior below.
        parent_method = (
            "lstm_apgnc_plus"
            if config["use_lstm"]
            else "apgnc_plus"
        )

        super().__init__(
            A=A,
            B=B,
            args=args,
            method=parent_method,
        )

        self.method = method
        self.use_momentum = config["use_momentum"]
        self.use_lstm_controller = config["use_lstm"]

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

        # z^k in the paper.
        iterate = zero

        # z^{k-1}, used in the LSTM change feature.
        previous_iterate = zero

        # p^{k-1}, used in APGnc+ extrapolation.
        previous_proximal = zero

        if self.use_momentum:
            adaptive_beta = torch.full(
                (batch_size, 1),
                self.beta_init,
                device=measurement.device,
                dtype=measurement.dtype,
            )
        else:
            adaptive_beta = torch.zeros(
                batch_size,
                1,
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
            dtype=measurement.dtype,
        )

        proximal = zero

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

            proximal = core.mcp_prox(
                proximal_input,
                theta,
                q,
            )

            current_beta = adaptive_beta

            if self.use_momentum:
                extrapolated = (
                    proximal
                    + current_beta
                    * (
                        proximal
                        - previous_proximal
                    )
                )

                proximal_value = core.layer_objective(
                    proximal,
                    measurement,
                    self.A,
                    theta,
                    q,
                    gamma,
                )

                extrapolated_value = core.layer_objective(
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

            else:
                # Standard ALePOM behavior.
                next_iterate = proximal

                accept_extrapolation = torch.zeros(
                    batch_size,
                    device=measurement.device,
                    dtype=torch.bool,
                )

                adaptive_beta = torch.zeros_like(
                    adaptive_beta
                )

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

def make_model(name, A, B, args):
    if name not in METHOD_CONFIGS:
        raise ValueError(f"Unknown analytical recovery model: {name}")
    return PaperRecoveryModel(A, B, args, name)
