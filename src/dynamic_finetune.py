# -*- coding: utf-8 -*-
"""Bayesian dynamic fine-tuning.

The procedure updates the posterior over the learnable parameters ``theta`` of
BH-PEFT (the Bayesian Prefix encoder and the Bayesian scaled parallel adapter)
over a stream of datasets ``D_1, ..., D_T``:

"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from adapters import ConfigUnion, ParBnConfig, PrefixTuningConfig
from torchbnn import BayesLinear


# ---------------------------------------------------------------------------
# Model / distribution helpers
# ---------------------------------------------------------------------------
def build_bh_peft_config(
    r_P: int = 8,
    r_A: int = 8,
    hidden_size: int = 768,
    prior_mu: float = 0.0,
    prior_sigma: float = 1.0,
    delta: float = 0.03,
) -> ConfigUnion:
    """Build the BH-PEFT configuration (Section 4.1).

    ``r_P`` is the Prefix bottleneck and ``r_A`` the adapter bottleneck.  The
    library expresses the adapter bottleneck as ``hidden_size // reduction_factor``,
    so ``r_A=8`` with RoBERTa-base (hidden_size=768) corresponds to
    ``reduction_factor=96``.

    ``prior_sigma=1.0`` gives the standard Gaussian prior used at the initial
    dynamic round (Eq. 27); the static method in Section 4.2.3 uses 0.1.  The KL
    term below is computed explicitly, so these fields only describe the prior
    statistics carried by the layers.
    """
    reduction_factor = hidden_size // r_A
    prior_kwargs = dict(prior_mu=prior_mu, prior_sigma=prior_sigma, delta=delta)
    return ConfigUnion(
        PrefixTuningConfig(bottleneck_size=r_P, **prior_kwargs),
        ParBnConfig(reduction_factor=reduction_factor, **prior_kwargs),
    )


def capture_posterior(model: torch.nn.Module) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Return the current variational posterior ``q_t`` of every Bayesian layer.

    The returned mapping (module name -> (mu, log_sigma)) is a sufficient
    statistic of the round's data and is used as the prior in the next round.
    Storing only these tensors keeps the memory footprint constant across rounds
    (Section 5).
    """
    posterior: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for name, module in model.named_modules():
        if not isinstance(module, BayesLinear):
            continue
        posterior[name] = (
            module.weight_mu.detach().clone(),
            module.weight_log_sigma.detach().clone(),
        )
        if module.bias:
            posterior[name + ".bias"] = (
                module.bias_mu.detach().clone(),
                module.bias_log_sigma.detach().clone(),
            )
    return posterior


def freeze_posterior(
    posterior: Dict[str, Tuple[torch.Tensor, torch.Tensor]]
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Detach a captured posterior so it is not modified by later updates."""
    return {name: (mu.detach().clone(), log_sigma.detach().clone())
            for name, (mu, log_sigma) in posterior.items()}


def _diag_gaussian_kl(
    mu_q: torch.Tensor,
    log_sigma_q: torch.Tensor,
    mu_p: torch.Tensor,
    log_sigma_p: torch.Tensor,
) -> torch.Tensor:
    """KL(N(mu_q, sigma_q^2) || N(mu_p, sigma_p^2)) summed over entries."""
    device, dtype = mu_q.device, mu_q.dtype
    if not torch.is_tensor(mu_p):
        mu_p = torch.tensor(mu_p, device=device, dtype=dtype)
    if not torch.is_tensor(log_sigma_p):
        log_sigma_p = torch.tensor(log_sigma_p, device=device, dtype=dtype)
    mu_p = mu_p.to(device=device, dtype=dtype)
    log_sigma_p = log_sigma_p.to(device=device, dtype=dtype)

    var_q = torch.exp(2.0 * log_sigma_q)
    var_p = torch.exp(2.0 * log_sigma_p)
    return (log_sigma_p - log_sigma_q
            + (var_q + (mu_q - mu_p) ** 2) / (2.0 * var_p)
            - 0.5).sum()


def kl_divergence(
    model: torch.nn.Module,
    prior_posterior: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    reduction: str = "sum",
) -> torch.Tensor:
    """KL(q_t || p_t) for the current model ``q_t``.

    If ``prior_posterior`` is None the prior is the standard Gaussian ``N(0, I)``
    (initial round); otherwise it is the posterior captured at the end of
    the previous round.
    """
    kl_sum = torch.zeros((), device=next(model.parameters()).device)
    num_entries = 0

    for name, module in model.named_modules():
        if not isinstance(module, BayesLinear):
            continue

        if prior_posterior is None:
            mu_prior, log_sigma_prior = 0.0, 0.0  # N(0, 1)
        else:
            mu_prior, log_sigma_prior = prior_posterior[name]

        kl_sum = kl_sum + _diag_gaussian_kl(
            module.weight_mu, module.weight_log_sigma, mu_prior, log_sigma_prior)
        num_entries += module.weight_mu.numel()

        if module.bias:
            if prior_posterior is None:
                bias_mu_prior, bias_log_sigma_prior = 0.0, 0.0
            else:
                bias_mu_prior, bias_log_sigma_prior = prior_posterior[name + ".bias"]
            kl_sum = kl_sum + _diag_gaussian_kl(
                module.bias_mu, module.bias_log_sigma,
                bias_mu_prior, bias_log_sigma_prior)
            num_entries += module.bias_mu.numel()

    if reduction == "sum":
        return kl_sum
    if reduction == "mean":
        return kl_sum / max(num_entries, 1)
    raise ValueError(f"Unsupported reduction: {reduction}")


# ---------------------------------------------------------------------------
# ELBO and one round of variational inference (Algorithm 1)
# ---------------------------------------------------------------------------
def expected_log_likelihood(
    model: torch.nn.Module,
    dataloader: DataLoader,
    num_mc_samples: int = 1,
    device: Optional[torch.device] = None,
    reduction: str = "sum",
) -> float:
    """Monte-Carlo estimate of E_q[sum_{i in D} log p(y_i | x_i, theta)] (Eq. 24).

    Each forward pass samples one weight configuration from the Bayesian layers.
    ``reduction="sum"`` matches Eq. (22); use ``"mean"`` for the per-example value.
    """
    device = device or next(model.parameters()).device
    model.eval()
    total_nll = 0.0
    count = 0

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v
                     for k, v in batch.items()}
            losses = [model(**batch).loss for _ in range(num_mc_samples)]
            batch_size = batch["labels"].shape[0]
            total_nll += torch.stack(losses).mean().item() * batch_size
            count += batch_size

    total_ll = -total_nll
    if reduction == "sum":
        return total_ll
    if reduction == "mean":
        return total_ll / max(count, 1)
    raise ValueError(f"Unsupported reduction: {reduction}")


def negative_elbo(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    num_examples: int,
    prior_posterior: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    num_mc_samples: int = 1,
    kl_weight: float = 1.0,
    reduction: str = "sum",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(-ELBO_batch, mean NLL, KL)`` for one mini-batch.

    The paper sums the log-likelihood over the round's data:

        -ELBO = sum_{i in D_t} NLL_i + KL(q_t || p_t).

    For a batch of ``B`` examples out of ``N = num_examples``, the contribution is

        B * mean_NLL + (B / N) * kl_weight * KL,

    so summing over all batches of an epoch reproduces ``sum_i NLL_i + KL``
    """
    if num_examples <= 0:
        raise ValueError("num_examples must be positive.")

    losses = [model(**batch).loss for _ in range(num_mc_samples)]
    mean_nll = torch.stack(losses).mean()
    kl = kl_divergence(model, prior_posterior=prior_posterior, reduction=reduction)

    batch_size = batch["labels"].shape[0]
    batch_loss = batch_size * mean_nll + (batch_size / num_examples) * kl_weight * kl
    return batch_loss, mean_nll, kl


def train_dynamic_round(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    prior_posterior: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    num_epochs: int = 10,
    num_mc_samples: int = 1,
    kl_weight: float = 1.0,
    reduction: str = "sum",
    device: Optional[torch.device] = None,
) -> List[float]:
    """Run one dynamic round (Step 2, Algorithm 1) and return epoch losses.

    The prior is ``N(0, I)`` when ``prior_posterior`` is None (round 1) and the
    previous round's posterior otherwise (Eq. 27).  Returned epoch losses are the
    per-example negative ELBO ``sum_i NLL_i / N + KL / N``.
    """
    device = device or next(model.parameters()).device
    num_examples = len(dataloader.dataset)
    model.train()
    epoch_losses: List[float] = []

    for _ in range(num_epochs):
        running = 0.0
        for batch in dataloader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v
                     for k, v in batch.items()}
            optimizer.zero_grad()
            loss, _, _ = negative_elbo(
                model,
                batch,
                num_examples=num_examples,
                prior_posterior=prior_posterior,
                num_mc_samples=num_mc_samples,
                kl_weight=kl_weight,
                reduction=reduction,
            )
            loss.backward()
            optimizer.step()
            running += loss.item()
        epoch_losses.append(running / num_examples)

    return epoch_losses


# ---------------------------------------------------------------------------
# Section 5: the dynamic procedure
# ---------------------------------------------------------------------------
def bayesian_dynamic_finetune(
    model: torch.nn.Module,
    round_dataloaders: Sequence[DataLoader],
    optimizer: Optional[torch.optim.Optimizer] = None,
    learning_rate: float = 5e-5,
    num_epochs_per_round: int = 10,
    num_mc_samples: int = 1,
    kl_weight: float = 1.0,
    reduction: str = "sum",
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, List[Dict[str, object]]]:
    """Bayesian dynamic fine-tuning over a stream of datasets (Section 5).

    For round ``t = 1, ..., T``:

    * Step 1: set ``p_1 = N(0, I)``; for ``t > 1`` set ``p_t = q_{t-1}`` by
      capturing the previous round's posterior.
    * Step 2: update ``q_t`` by maximising the ELBO on ``D_t``, whose data term is
      summed over ``D_t`` (so the likelihood/KL trade-off scales with ``|D_t|``).

    ``round_dataloaders[t]`` is the data arriving at round ``t``.  The model is
    updated in place; the per-round posterior is captured before the next round
    and used as its prior.  Returns the final model and a history of round
    losses.
    """
    device = device or next(model.parameters()).device
    model.to(device)

    if optimizer is None:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=learning_rate,
        )

    history: List[Dict[str, object]] = []

    for round_index, dataloader in enumerate(round_dataloaders, start=1):
        if round_index == 1:
            prior_posterior = None  # p_1 = N(0, I)
            prior_name = "N(0, I)"
        else:
            # The model currently holds q_{t-1}; it becomes the prior p_t.
            prior_posterior = freeze_posterior(capture_posterior(model))
            prior_name = f"posterior_{round_index - 1}"

        epoch_losses = train_dynamic_round(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            prior_posterior=prior_posterior,
            num_epochs=num_epochs_per_round,
            num_mc_samples=num_mc_samples,
            kl_weight=kl_weight,
            reduction=reduction,
            device=device,
        )

        history.append({
            "round": round_index,
            "prior": prior_name,
            "num_examples": len(dataloader.dataset),
            "epoch_losses": epoch_losses,
        })

    return model, history
