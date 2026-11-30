# Source Code — A Bayesian Hybrid Parameter-Efficient Fine-Tuning Method for Large Language Models

Snapshot of the code used for the paper (INFORMS *Journal on Computing*,
`10.1287/ijoc.2025.1474`). It contains three parts only:

1. **BH-PEFT fine-tuning** — Bayesian Prefix-tuning (attention) + Bayesian scaled
   parallel adapter (feed-forward).
2. **Uncertainty estimation** — Monte-Carlo sampling over the learned weight
   distributions.
3. **Bayesian dynamic fine-tuning** — the posterior of one round becomes the prior
   of the next round.

---

## 1. Environment

```bash
cd src
pip install -r requirements.txt
```

`adapters/` and `torchbnn/` are **vendored, modified copies** of the open-source
libraries that implement the Bayesian layers. They are not pip dependencies. Run the
scripts from inside `src/` (or `export PYTHONPATH=/path/to/repo/src`) so that
`import adapters` and `import torchbnn` resolve to these local copies.

---

## 2. Method

BH-PEFT replaces the two projection matrices of the Prefix encoder and of the scaled
parallel adapter with `BayesLinear` layers:

```
w = mu + exp(log_sigma) * eps,      eps ~ N(0, I)

-ELBO = sum_i NLL_i + KL(q(theta) || p(theta))          (Eq. 22)
KL(q || p) = sum over parameter entries                 (Eq. 26)

# mini-batch of B examples out of N:
batch_loss = B * mean_NLL + (B / N) * kl_weight * KL
```

The log-likelihood is a sum over the dataset (not a batch mean), so the KL term
is down-weighted as the dataset grows; `train.py` records `B * mean_NLL +
(B / N) * kl_weight * KL` and `dynamic_finetune.py` uses the same normalization.

| Piece | File |
|---|---|
| Reparameterised Gaussian layer (`BayesLinear`) | `torchbnn/modules/linear.py` |
| KL divergence (`BKLLoss`, supports a `prior_model`) | `torchbnn/modules/loss.py`, `torchbnn/functional.py` |
| `prior_mu`, `prior_sigma`, `delta` config fields | `adapters/configuration/adapter_config.py` |
| Bayesian Prefix encoder (both projections) | `adapters/methods/prefix_tuning.py` |
| Bayesian scaled parallel adapter | `adapters/methods/modeling.py` |
| ELBO training loop | `train.py` (`ModifiedTrainer`) |
---

## 3. Files

| File | Purpose |
|---|---|
| `paths.py` | shared `--data_root / --model_root / --output_root` handling |
| `load_data.py` | dataset loaders (SST2, IMDB, AG's News, CSQA, Drug Reviews) and the SST2 round splitter |
| `train.py` | BH-PEFT fine-tuning (grid search, multi-seed) |
| `evaluate_uncertainty.py` | uncertainty estimation and rejection curves |
| `dynamic_finetune.py` | Bayesian dynamic fine-tuning functions (prior ← previous posterior) |
| `adapters/`, `torchbnn/` | modified libraries implementing the Bayesian layers |

---

## 4. Path configuration

Every script accepts:

```
--data_root    root of the datasets      (default: <repo>/data)
--model_root   root of backbone weights  (default: <repo>/models)
--output_root  root of run outputs       (default: <repo>/outputs)
```

Registry entries are relative to these roots (e.g. `roberta-base`, `sst2`).
Absolute paths passed by the user are used unchanged. The defaults can also be set
through `BH_PEFT_DATA_ROOT`, `BH_PEFT_MODEL_ROOT` and `BH_PEFT_OUTPUT_ROOT`.

Datasets follow `../data/README.md`. 

---

## 5. Quick start

```bash
cd src
export PYTHONPATH=$PWD

# BH-PEFT fine-tuning on imdb (repeat with --seed 1..5)
python train.py --dataset imdb --model roberta --seed 42 \
                --data_root ../data --model_root ../models --output_root ../outputs

# Uncertainty estimation for the trained adapter
python evaluate_uncertainty.py --dataset imdb \
                --data_root ../data --model_root ../models --output_root ../outputs

```

---
