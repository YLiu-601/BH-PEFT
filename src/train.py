# -*- coding: utf-8 -*-

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import math
import time
import random
import argparse
import itertools
import importlib
from dataclasses import dataclass
from typing import Dict, Any, Optional, Union

import numpy as np
import torch
import adapters
import torchbnn as bnn

from adapters import (
    ConfigUnion,
    ParBnConfig,
    PrefixTuningConfig,
    AdapterTrainer,
)
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoModelForMultipleChoice,
    RobertaConfig,
    RobertaForSequenceClassification,
    DebertaV2Config,
    DebertaV2ForSequenceClassification,
    GPT2Config,
    GPT2ForSequenceClassification,
    ElectraConfig,
    ElectraForSequenceClassification,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    PreTrainedTokenizerBase,
    set_seed,
)
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    mean_squared_error,
    mean_absolute_error,
)

from paths import add_path_args, resolve_path

# =========================================================

MODEL_REGISTRY = {
    "roberta": {
        "model_path": "roberta-base",
        "max_length": 512,
    },
    "deberta": {
        "model_path": "deberta-v3-base",
        "max_length": 512,
    },
    "gpt2": {
        "model_path": "gpt2",
        "max_length": 512,
    },
    "electra_base": {
        "model_path": "electra-base-discriminator",
        "max_length": 512,
    },
}

# =========================================================

DATASET_REGISTRY = {
    "sst2": {
        "loader_name": "load_SST2",
        "data_path": "sst2",
        "task_type": "classification",
        "task_format": "sequence_classification",
    },
    "imdb": {
        "loader_name": "New_imdb",
        "data_path": "imdb",
        "task_type": "classification",
        "task_format": "sequence_classification",
    },
    "agnews": {
        "loader_name": "Ag_news_cls",
        "data_path": "ag_news",
        "task_type": "classification",
        "task_format": "sequence_classification",
    },
    "csqa": {
        "loader_name": "load_CSQA",
        "data_path": "commonsense_qa",
        "task_type": "classification",
        "task_format": "multiple_choice",
    },
    "drug": {
        "loader_name": "Drug_regression",
        "data_path": "drug_review",
        "task_type": "regression",
        "task_format": "sequence_regression",
    },
}



# =========================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def save_json(obj: Dict[str, Any], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1", "y"):
        return True
    if v.lower() in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


# =========================================================
# Multiple Choice Data Collator
# =========================================================
@dataclass
class DataCollatorForMultipleChoice:
    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    return_tensors: str = "pt"

    def __call__(self, features):
        labels = [feature["labels"] for feature in features]
        batch_size = len(features)
        num_choices = len(features[0]["input_ids"])

        flattened_features = []
        for feature in features:
            for i in range(num_choices):
                item = {
                    "input_ids": feature["input_ids"][i],
                    "attention_mask": feature["attention_mask"][i],
                }
                if "token_type_ids" in feature:
                    item["token_type_ids"] = feature["token_type_ids"][i]
                flattened_features.append(item)

        batch = self.tokenizer.pad(
            flattened_features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )

        batch = {k: v.view(batch_size, num_choices, -1) for k, v in batch.items()}
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch


# =========================================================

def get_num_labels_and_mappings(dataset_obj, train_dataset, task_type: str, task_format: str):
    if task_type == "regression":
        return 1, None, None

    if task_format == "multiple_choice":
        # CommonsenseQA has five answer options (A-E).
        id2label = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}
        label2id = {v: k for k, v in id2label.items()}
        return 5, id2label, label2id

    id2label = None
    label2id = None

    if hasattr(dataset_obj, "id2label") and callable(dataset_obj.id2label):
        id2label = dataset_obj.id2label()

    if id2label is None:
        if "labels" in train_dataset.features:
            feat = train_dataset.features["labels"]
        elif "label" in train_dataset.features:
            feat = train_dataset.features["label"]
        else:
            raise ValueError("Cannot find label field in dataset.")

        if hasattr(feat, "names") and feat.names is not None:
            id2label = {i: name for i, name in enumerate(feat.names)}
        else:
            all_labels = sorted(
                list(set(train_dataset["labels"] if "labels" in train_dataset.column_names else train_dataset["label"]))
            )
            id2label = {i: str(v) for i, v in enumerate(all_labels)}

    label2id = {v: k for k, v in id2label.items()}
    num_labels = len(id2label)
    return num_labels, id2label, label2id


def load_dataset_from_registry(dataset_name: str, tokenizer, data_root: str):
    if dataset_name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset: {dataset_name}. Options={list(DATASET_REGISTRY.keys())}")

    dataset_cfg = DATASET_REGISTRY[dataset_name]
    module = importlib.import_module("load_data")
    loader_cls = getattr(module, dataset_cfg["loader_name"])

    data_path = resolve_path(data_root, dataset_cfg["data_path"])
    dataset_obj = loader_cls(data_path, tokenizer)
    loaded = dataset_obj.load_data()

    if len(loaded) == 3:
        train_dataset, eval_dataset, test_dataset = loaded
    elif len(loaded) == 2:
        train_dataset, eval_dataset = loaded
        test_dataset = None
    else:
        raise ValueError("load_data() must return 2 or 3 datasets.")

    task_type = dataset_cfg["task_type"]
    task_format = dataset_cfg["task_format"]

    num_labels, id2label, label2id = get_num_labels_and_mappings(
        dataset_obj=dataset_obj,
        train_dataset=train_dataset,
        task_type=task_type,
        task_format=task_format,
    )

    return dataset_obj, train_dataset, eval_dataset, test_dataset, task_type, task_format, num_labels, id2label, label2id


def choose_model_selection_dataset(dataset_name, eval_dataset, test_dataset):
    """Model selection always uses the validation split (Appendix F).

    Using the test split here would leak the reported test metrics.
    """
    return eval_dataset, "eval"


# =========================================================

def build_compute_metrics(task_type: str, task_format: str):
    if task_type == "regression":
        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            if isinstance(predictions, tuple):
                predictions = predictions[0]

            preds = np.squeeze(predictions)
            labels = np.squeeze(labels)

            mse = mean_squared_error(labels, preds)
            mae = mean_absolute_error(labels, preds)
            rmse = math.sqrt(mse)

            return {
                "mse": mse,
                "mae": mae,
                "rmse": rmse,
            }
        return compute_metrics

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]

        predictions = np.argmax(logits, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average="weighted", zero_division=0
        )
        acc = accuracy_score(labels, predictions)

        return {
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return compute_metrics


def get_metric_for_best_model(task_type: str):
    # Appendix F: Eval MSE for regression, Eval Accuracy for classification.
    if task_type == "regression":
        return "eval_mse", False
    return "eval_accuracy", True


# =========================================================

class ModifiedTrainer(AdapterTrainer):
    """Trainer for the negative ELBO of Eq. (22).

    -ELBO = sum_{i in D} NLL_i + KL(q || p)                    (Eq. 22)
    KL(q || p) = sum of the per-entry Gaussian KL over all Bayesian
    parameter matrices (Eq. 26).

    A mini-batch of B examples out of N contributes

        B * mean_NLL + (B / N) * kl_weight * KL,

    so summing over all batches of an epoch gives sum_i NLL_i + kl_weight * KL
    and the KL term is down-weighted as the round's dataset grows.
    ``kl_weight`` is 1.0 in Eq. (22); it is exposed so ablations / grid search
    can adjust the likelihood/KL trade-off.  The log-likelihood term is a
    Monte-Carlo estimate from ``num_mc_samples`` stochastic forward passes
    (Eq. 24); one sample (the default) is an unbiased estimate.
    """

    def __init__(self, *args, kl_weight: float = 1.0, num_mc_samples: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.kl_weight = float(kl_weight)
        self.num_mc_samples = int(num_mc_samples)
        # Eq. (26): sum of the KL over parameter matrices, not a per-entry mean.
        # With prior_model=None this uses each BayesLinear's (prior_mu, prior_sigma).
        self.kl_loss_fn = bnn.BKLLoss(reduction="sum", last_layer_only=False)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        allowed_keys = {"input_ids", "attention_mask", "labels", "token_type_ids"}
        forward_inputs = {k: v for k, v in inputs.items() if k in allowed_keys}

        losses = []
        outputs = None
        for _ in range(self.num_mc_samples):
            outputs = model(**forward_inputs)
            losses.append(outputs.loss)
        mean_nll = torch.stack(losses).mean()

        batch_size = forward_inputs["labels"].shape[0]
        num_examples = len(self.train_dataset) if self.train_dataset is not None else batch_size
        kl = self.kl_loss_fn(model)

        total_loss = batch_size * mean_nll + (batch_size / num_examples) * self.kl_weight * kl
        return (total_loss, outputs) if return_outputs else total_loss


# =========================================================
# BH-PEFT: Bayesian Prefix-tuning (attention) + Bayesian scaled parallel adapter (FFN)
# =========================================================
def build_bh_peft_config(args, trial_cfg):
    prior_kwargs = dict(prior_mu=args.prior_mu,
                        prior_sigma=args.prior_sigma,
                        delta=args.delta)
    return ConfigUnion(
        PrefixTuningConfig(
            bottleneck_size=trial_cfg["prefix_bottleneck_size"],
            **prior_kwargs),
        ParBnConfig(
            reduction_factor=trial_cfg["parbn_reduction_factor"],
            **prior_kwargs),
    )


def add_bh_peft_adapter(model, args, trial_cfg):
    config = build_bh_peft_config(args, trial_cfg)
    adapter_name = "BH-PEFT"
    model.add_adapter(adapter_name, config=config)
    model.train_adapter(adapter_name)
    return adapter_name


# =========================================================

def build_sequence_classification_model(model_key, model_path, num_labels, id2label=None, label2id=None):
    common_kwargs = {
        "num_labels": num_labels,
        "ignore_mismatched_sizes": True,
    }

    if id2label is not None:
        common_kwargs["id2label"] = id2label
    if label2id is not None:
        common_kwargs["label2id"] = label2id

    if model_key == "roberta":
        model = RobertaForSequenceClassification.from_pretrained(
            model_path,
            **common_kwargs,
        )
    elif model_key == "deberta":
        model = DebertaV2ForSequenceClassification.from_pretrained(
            model_path,
            **common_kwargs,
        )
    elif model_key == "gpt2":
        model = GPT2ForSequenceClassification.from_pretrained(
            model_path,
            **common_kwargs,
        )
    elif model_key == "electra_base":
        model = ElectraForSequenceClassification.from_pretrained(
            model_path,
            **common_kwargs,
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            **common_kwargs,
            trust_remote_code=False,
        )

    return model


def build_regression_model(model_key, model_path):
    if model_key == "roberta":
        model_config = RobertaConfig.from_pretrained(
            model_path,
            num_labels=1,
            problem_type="regression"
        )
        model = RobertaForSequenceClassification.from_pretrained(
            model_path,
            config=model_config,
            ignore_mismatched_sizes=True,
        )

    elif model_key == "deberta":
        model_config = DebertaV2Config.from_pretrained(
            model_path,
            num_labels=1,
            problem_type="regression"
        )
        model = DebertaV2ForSequenceClassification.from_pretrained(
            model_path,
            config=model_config,
            ignore_mismatched_sizes=True,
        )

    elif model_key == "gpt2":
        model_config = GPT2Config.from_pretrained(
            model_path,
            num_labels=1,
            problem_type="regression"
        )
        model = GPT2ForSequenceClassification.from_pretrained(
            model_path,
            config=model_config,
            ignore_mismatched_sizes=True,
        )

    elif model_key == "electra_base":
        model_config = ElectraConfig.from_pretrained(
            model_path,
            num_labels=1,
            problem_type="regression"
        )
        model = ElectraForSequenceClassification.from_pretrained(
            model_path,
            config=model_config,
            ignore_mismatched_sizes=True,
        )

    else:
        model_config = AutoConfig.from_pretrained(
            model_path,
            num_labels=1,
            problem_type="regression"
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            config=model_config,
            trust_remote_code=False,
            ignore_mismatched_sizes=True,
        )

    return model


def build_model_and_tokenizer(
    model_key: str,
    task_type: str,
    task_format: str,
    num_labels: int,
    id2label=None,
    label2id=None,
    model_root: str = "",
):
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_key}. Options={list(MODEL_REGISTRY.keys())}")

    model_cfg = MODEL_REGISTRY[model_key]
    model_path = resolve_path(model_root, model_cfg["model_path"])
    max_length = model_cfg["max_length"]

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=False,
        model_max_length=max_length,
        use_fast=False,
    )

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.sep_token is not None:
            tokenizer.pad_token = tokenizer.sep_token
        elif tokenizer.cls_token is not None:
            tokenizer.pad_token = tokenizer.cls_token

    if task_format == "multiple_choice":
        model = AutoModelForMultipleChoice.from_pretrained(
            model_path,
            trust_remote_code=False,
            num_labels=num_labels,
        )

    elif task_type == "regression":
        model = build_regression_model(
            model_key=model_key,
            model_path=model_path,
        )

    else:
        model = build_sequence_classification_model(
            model_key=model_key,
            model_path=model_path,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
        )

    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    adapters.init(model)
    return model, tokenizer


# =========================================================

def build_search_space(args):
    lrs = [float(x) for x in args.learning_rates.split(",")]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    epochs = [int(x) for x in args.epochs.split(",")]
    kl_weights = [float(x) for x in args.kl_weights.split(",")]
    prefix_sizes = [int(x) for x in args.prefix_bottleneck_sizes.split(",")]
    parbn_rfs = [int(x) for x in args.parbn_reduction_factors.split(",")]

    search_space = []
    for lr, bs, ep, kl, ps, rf in itertools.product(
        lrs, batch_sizes, epochs, kl_weights, prefix_sizes, parbn_rfs
    ):
        search_space.append({
            "learning_rate": lr,
            "batch_size": bs,
            "num_train_epochs": ep,
            "kl_weight": kl,
            "prefix_bottleneck_size": ps,
            "parbn_reduction_factor": rf,
        })

    return search_space


# =========================================================

def train_one_trial(
    trial_id: int,
    trial_cfg: Dict[str, Any],
    args,
    dataset_name: str,
    task_type: str,
    task_format: str,
    num_labels: int,
    id2label,
    label2id,
    train_dataset,
    eval_dataset,
    test_dataset,
    base_output_dir: str,
):
    trial_dir = os.path.join(base_output_dir, f"trial_{trial_id:03d}")
    ensure_dir(trial_dir)

    model, tokenizer = build_model_and_tokenizer(
        model_key=args.model,
        task_type=task_type,
        task_format=task_format,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        model_root=args.model_root,
    )

    adapter_name = add_bh_peft_adapter(model=model, args=args, trial_cfg=trial_cfg)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_percentage = 100.0 * trainable_params / total_params

    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")
    print(f"Trainable percentage: {trainable_percentage:.4f}%")

    model_selection_dataset, selection_split = choose_model_selection_dataset(
        dataset_name=dataset_name,
        eval_dataset=eval_dataset,
        test_dataset=test_dataset,
    )

    compute_metrics = build_compute_metrics(task_type, task_format)

    if task_format == "multiple_choice":
        data_collator = DataCollatorForMultipleChoice(tokenizer=tokenizer)
    else:
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    metric_for_best_model, greater_is_better = get_metric_for_best_model(task_type)

    training_args = TrainingArguments(
        output_dir=trial_dir,
        overwrite_output_dir=True,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        learning_rate=trial_cfg["learning_rate"],
        per_device_train_batch_size=trial_cfg["batch_size"],
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=trial_cfg["num_train_epochs"],
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        fp16=args.fp16,
        load_best_model_at_end=True,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=greater_is_better,
        save_total_limit=2,
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = ModifiedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=model_selection_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        kl_weight=trial_cfg["kl_weight"],
        num_mc_samples=args.num_mc_samples,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_threshold,
            )
        ],
    )

    start_time = time.time()
    train_result = trainer.train()
    train_seconds = time.time() - start_time

    selection_metrics = trainer.evaluate(
        eval_dataset=model_selection_dataset,
        metric_key_prefix=selection_split
    )

    aux_eval_metrics = None
    aux_test_metrics = None

    if eval_dataset is not None:
        aux_eval_metrics = trainer.evaluate(eval_dataset=eval_dataset, metric_key_prefix="eval")

    if test_dataset is not None:
        aux_test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")

    best_adapter_dir = os.path.join(trial_dir, "best_adapter")
    best_tokenizer_dir = os.path.join(trial_dir, "tokenizer")
    best_full_model_dir = os.path.join(trial_dir, "best_full_model")

    ensure_dir(best_adapter_dir)
    ensure_dir(best_tokenizer_dir)
    ensure_dir(best_full_model_dir)

    tokenizer.save_pretrained(best_tokenizer_dir)
    model.save_adapter(best_adapter_dir, adapter_name=adapter_name, with_head=True)
    trainer.save_model(best_full_model_dir)

    result = {
        "trial_id": trial_id,
        "adapter_type": "BH-PEFT",
        "trial_cfg": trial_cfg,
        "selection_split": selection_split,
        "train_runtime_seconds": train_seconds,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "train_metrics": train_result.metrics if hasattr(train_result, "metrics") else {},
        "selection_metrics": selection_metrics,
        "eval_metrics": aux_eval_metrics,
        "test_metrics": aux_test_metrics,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_percentage": trainable_percentage,
        "adapter_dir": best_adapter_dir,
        "tokenizer_dir": best_tokenizer_dir,
        "full_model_dir": best_full_model_dir,
    }

    save_json(result, os.path.join(trial_dir, "trial_result.json"))
    return result


# =========================================================

def select_best_result(all_results, task_type: str):
    if task_type == "regression":
        def key_fn(x):
            split = x["selection_split"]
            return x["selection_metrics"][f"{split}_mse"]
        all_results = sorted(all_results, key=key_fn)
    else:
        def key_fn(x):
            split = x["selection_split"]
            return x["selection_metrics"][f"{split}_accuracy"]
        all_results = sorted(all_results, key=key_fn, reverse=True)

    return all_results[0]


# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()
    add_path_args(parser)

    parser.add_argument("--dataset", type=str, default="sst2", choices=list(DATASET_REGISTRY.keys()))
    parser.add_argument("--model", type=str, default="roberta", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda_visible_devices", type=str, default="0")

    # Bayesian
    parser.add_argument("--prior_mu", type=float, default=0.0)
    parser.add_argument("--prior_sigma", type=float, default=0.1)
    parser.add_argument("--delta", type=float, default=0.03)

    # train
    parser.add_argument("--fp16", type=str2bool, default=True)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--logging_steps", type=int, default=200)

    # early stop
    parser.add_argument("--early_stopping_patience", type=int, default=5)
    parser.add_argument("--early_stopping_threshold", type=float, default=0.0)

    # shared grid search
    parser.add_argument("--learning_rates", type=str, default="5e-5")
    parser.add_argument("--batch_sizes", type=str, default="32")
    parser.add_argument("--epochs", type=str, default="15")

    # BH-PEFT: r_P = prefix_bottleneck_sizes, r_A = hidden_size / parbn_reduction_factors.
    # Paper: r_P = 8, r_A = 8. RoBERTa-base hidden_size=768 => reduction_factor = 768 / 8 = 96.
    parser.add_argument("--kl_weights", type=str, default="1.0",
                        help="Coefficient on the KL term; "
                             "comma-separated values define a grid.")
    parser.add_argument("--num_mc_samples", type=int, default=1,
                        help="Monte-Carlo samples per step.")
    parser.add_argument("--prefix_bottleneck_sizes", type=str, default="8",
                        help="Prefix bottleneck r_P.")
    parser.add_argument("--parbn_reduction_factors", type=str, default="96",
                        help="Adapter bottleneck r_A = hidden_size / reduction_factor "
                             "(96 -> r_A=8 for RoBERTa-768).")

    return parser.parse_args()


# =========================================================
# main
# =========================================================
def main():
    args = parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    seed_everything(args.seed)

    run_name = f"BH-PEFT_{args.dataset}_{args.model}_seed{args.seed}"
    base_output_dir = os.path.join(args.output_root, run_name)
    ensure_dir(base_output_dir)

    tmp_model_path = resolve_path(args.model_root, MODEL_REGISTRY[args.model]["model_path"])
    tokenizer = AutoTokenizer.from_pretrained(
        tmp_model_path,
        trust_remote_code=False,
        model_max_length=MODEL_REGISTRY[args.model]["max_length"],
        use_fast=False,
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.sep_token is not None:
            tokenizer.pad_token = tokenizer.sep_token
        elif tokenizer.cls_token is not None:
            tokenizer.pad_token = tokenizer.cls_token

    dataset_obj, train_dataset, eval_dataset, test_dataset, task_type, task_format, num_labels, id2label, label2id = \
        load_dataset_from_registry(args.dataset, tokenizer, args.data_root)

    info = {
        "dataset": args.dataset,
        "model": args.model,
        "adapter_type": "BH-PEFT",
        "task_type": task_type,
        "task_format": task_format,
        "train_size": len(train_dataset) if train_dataset is not None else None,
        "eval_size": len(eval_dataset) if eval_dataset is not None else None,
        "test_size": len(test_dataset) if test_dataset is not None else None,
        "num_labels": num_labels,
    }
    print("=" * 100)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print("=" * 100)

    search_space = build_search_space(args)
    print(f"[INFO] Total trials: {len(search_space)}")

    all_results = []

    for trial_id, trial_cfg in enumerate(search_space, start=1):
        print("\n" + "-" * 100)
        print(f"[TRIAL {trial_id}/{len(search_space)}] {trial_cfg}")
        print("-" * 100)

        trial_result = train_one_trial(
            trial_id=trial_id,
            trial_cfg=trial_cfg,
            args=args,
            dataset_name=args.dataset,
            task_type=task_type,
            task_format=task_format,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            test_dataset=test_dataset,
            base_output_dir=base_output_dir,
        )

        all_results.append(trial_result)

        if task_type == "regression":
            split = trial_result["selection_split"]
            print(
                "[RESULT] adapter_type=BH-PEFT, "
                f"selection_split={split}, "
                f"{split}_mse={trial_result['selection_metrics'][f'{split}_mse']:.6f}"
            )
            if trial_result["eval_metrics"] is not None:
                print(f"[AUX] eval_mse={trial_result['eval_metrics']['eval_mse']:.6f}")
            if trial_result["test_metrics"] is not None:
                print(f"[AUX] test_mse={trial_result['test_metrics']['test_mse']:.6f}")
        else:
            split = trial_result["selection_split"]
            print(
                "[RESULT] adapter_type=BH-PEFT, "
                f"selection_split={split}, "
                f"{split}_accuracy={trial_result['selection_metrics'][f'{split}_accuracy']:.6f}"
            )
            if trial_result["eval_metrics"] is not None:
                print(
                    f"[AUX] eval_f1={trial_result['eval_metrics']['eval_f1']:.6f}, "
                    f"eval_acc={trial_result['eval_metrics']['eval_accuracy']:.6f}"
                )
            if trial_result["test_metrics"] is not None:
                print(
                    f"[AUX] test_f1={trial_result['test_metrics']['test_f1']:.6f}, "
                    f"test_acc={trial_result['test_metrics']['test_accuracy']:.6f}"
                )

    best_result = select_best_result(all_results, task_type)

    summary = {
        "run_name": run_name,
        "dataset": args.dataset,
        "model": args.model,
        "adapter_type": "BH-PEFT",
        "task_type": task_type,
        "task_format": task_format,
        "seed": args.seed,
        "search_space_size": len(search_space),
        "best_result": best_result,
        "all_results": all_results,
    }
    save_json(summary, os.path.join(base_output_dir, "grid_search_summary.json"))

    best_txt = os.path.join(base_output_dir, "best_run_summary.txt")
    with open(best_txt, "w", encoding="utf-8") as f:
        f.write(f"run_name={run_name}\n")
        f.write(f"dataset={args.dataset}\n")
        f.write(f"model={args.model}\n")
        f.write("adapter_type=BH-PEFT\n")
        f.write(f"task_type={task_type}\n")
        f.write(f"task_format={task_format}\n")
        f.write(f"best_trial_id={best_result['trial_id']}\n")
        f.write(f"selection_split={best_result['selection_split']}\n")
        f.write(f"best_checkpoint={best_result['best_checkpoint']}\n")
        f.write(f"best_metric={best_result['best_metric']}\n")
        f.write(f"best_adapter_dir={best_result['adapter_dir']}\n")
        f.write(f"best_full_model_dir={best_result['full_model_dir']}\n")
        f.write(f"best_tokenizer_dir={best_result['tokenizer_dir']}\n")
        f.write(f"best_trial_cfg={json.dumps(best_result['trial_cfg'], ensure_ascii=False)}\n")
        f.write(f"selection_metrics={json.dumps(best_result['selection_metrics'], ensure_ascii=False)}\n")
        f.write(f"eval_metrics={json.dumps(best_result['eval_metrics'], ensure_ascii=False)}\n")
        f.write(f"test_metrics={json.dumps(best_result['test_metrics'], ensure_ascii=False)}\n")
        f.write(f"trainable_percentage={best_result['trainable_percentage']:.6f}\n")

    print("\n" + "=" * 100)
    print("[DONE] Grid search finished.")
    print("[BEST] adapter_type=BH-PEFT")
    print(f"[BEST] trial_id={best_result['trial_id']}")
    print(f"[BEST] selection_split={best_result['selection_split']}")
    print(f"[BEST] cfg={best_result['trial_cfg']}")
    print(f"[BEST] adapter_dir={best_result['adapter_dir']}")
    print(f"[BEST] full_model_dir={best_result['full_model_dir']}")
    print(f"[BEST] tokenizer_dir={best_result['tokenizer_dir']}")
    print(f"[BEST] selection_metrics={best_result['selection_metrics']}")
    print(f"[BEST] eval_metrics={best_result['eval_metrics']}")
    print(f"[BEST] test_metrics={best_result['test_metrics']}")
    print("=" * 100)


if __name__ == "__main__":
    main()
