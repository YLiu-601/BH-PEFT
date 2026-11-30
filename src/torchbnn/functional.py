import math
import torch

from .modules import BayesLinear


def _kl_loss(mu_0, log_sigma_0, mu_1, log_sigma_1):
    """
    Calculate KL divergence between two Normal distributions.
    Returns a scalar tensor (sum over all elements).
    """
    if isinstance(log_sigma_1, torch.Tensor):
        kl = (
            log_sigma_1 - log_sigma_0
            + (torch.exp(log_sigma_0) ** 2 + (mu_0 - mu_1) ** 2) / (2 * torch.exp(log_sigma_1) ** 2)
            - 0.5
        )
    else:
        kl = (
            log_sigma_1 - log_sigma_0
            + (torch.exp(log_sigma_0) ** 2 + (mu_0 - mu_1) ** 2) / (2 * math.exp(log_sigma_1) ** 2)
            - 0.5
        )

    return kl.sum()  # scalar tensor


def bayesian_kl_loss(model, reduction='mean', last_layer_only=False, prior_model=None):
    """
    Calculate KL divergence across Bayesian layers in a model.
    Returns a scalar tensor.
    """
    device = next(model.parameters()).device

    # ===== Case 1: KL to fixed prior in each layer =====
    if prior_model is None:
        kl = torch.tensor(0.0, device=device)      # scalar []
        kl_sum = torch.tensor(0.0, device=device)  # scalar []
        n = 0                                      # Python int

        for m in model.modules():
            if isinstance(m, BayesLinear):
                kl = _kl_loss(m.weight_mu, m.weight_log_sigma, m.prior_mu, m.prior_log_sigma).to(device)
                kl_sum = kl_sum + kl
                n += m.weight_mu.numel()


                if hasattr(m, "bias_mu") and m.bias_mu is not None:
                    kl = _kl_loss(m.bias_mu, m.bias_log_sigma, m.prior_mu, m.prior_log_sigma).to(device)
                    kl_sum = kl_sum + kl
                    n += m.bias_mu.numel()

        if last_layer_only or n == 0:
            return kl  # scalar tensor

        if reduction == 'mean':
            return kl_sum / n
        elif reduction == 'sum':
            return kl_sum
        else:
            raise ValueError(reduction + " is not valid")

    # ===== Case 2: KL to prior_model =====
    else:
        kl = torch.tensor(0.0, device=device)
        kl_sum = torch.tensor(0.0, device=device)
        n = 0

        current_model = model.module if isinstance(model, torch.nn.DataParallel) else model
        prior_model = prior_model.to(device)

        for (m, prior_m) in zip(current_model.modules(), prior_model.modules()):
            if isinstance(m, BayesLinear):
                # weight KL
                if hasattr(m, "weight_mu") and hasattr(prior_m, "weight_mu"):
                    kl = _kl_loss(
                        m.weight_mu, m.weight_log_sigma,
                        prior_m.weight_mu, prior_m.weight_log_sigma
                    ).to(device)
                    kl_sum = kl_sum + kl
                    n += m.weight_mu.numel()

                # bias KL
                if hasattr(m, 'bias_mu') and m.bias_mu is not None and hasattr(prior_m, 'bias_mu') and prior_m.bias_mu is not None:
                    kl = _kl_loss(
                        m.bias_mu, m.bias_log_sigma,
                        prior_m.bias_mu, prior_m.bias_log_sigma
                    ).to(device)
                    kl_sum = kl_sum + kl
                    n += m.bias_mu.numel()

        if last_layer_only:
            raise NotImplementedError("last_layer_only=True is not supported in this BH-PEFT version.")
        if n == 0:
            return kl_sum

        if reduction == 'mean':
            return kl_sum / n
        elif reduction == 'sum':
            return kl_sum
        else:
            raise ValueError(reduction + " is not valid")
