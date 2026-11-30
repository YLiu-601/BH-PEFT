# -*- coding: utf-8 -*-
"""Uncertainty quantification and rejection curves (Fig. 4, Table 4).

A Bayesian model still samples its weights at every forward pass. Drawing
``num_samples`` stochastic forward passes per input and aggregating the resulting
softmax probabilities gives:

* prediction  = argmax of the mean probability;
* uncertainty = variance (default), mutual information (``"mi"``) or KL (``"kl"``).

The rejection curve removes the top-x% most uncertain predictions and reports the
accuracy of the remaining ones.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from load_data import compute_metrics_cls


def evaluate_model(inference_model, dataset, data_collator=None):
    """Point-estimate evaluation (no uncertainty)."""
    eval_dataloader = DataLoader(dataset, batch_size=8, collate_fn=data_collator)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    inference_model.to(device)
    inference_model.eval()

    all_predictions = []
    all_labels = []
    for batch in tqdm(eval_dataloader):
        batch.to(device)
        with torch.no_grad():
            outputs = inference_model(**batch)
        predictions = outputs.logits.argmax(dim=-1)
        all_predictions.append(predictions)
        all_labels.append(batch["labels"])

    all_predictions = torch.cat(all_predictions).cpu().numpy()
    all_labels = torch.cat(all_labels).cpu().numpy()
    print({"accuracy": accuracy_score(all_labels, all_predictions)})
    print(compute_metrics_cls((all_predictions, all_labels)))


def evaluate_model_bayes(inference_model, dataset, num_samples=10, uncertainty_measure="variance",
                         num_bins=100, rejection_plot=False, data_collator=None,
                         output_dir=".", tag="SST2"):
    """Bayesian evaluation with uncertainty and (optionally) a rejection curve."""
    eval_dataloader = DataLoader(dataset, batch_size=8, collate_fn=data_collator)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    inference_model.to(device)
    inference_model.eval()

    all_predictions, all_labels, all_uncertainties = [], [], []
    var_probs = None
    for batch in tqdm(eval_dataloader):
        batch.to(device)
        probabilities = []

        for _ in range(num_samples):
            with torch.no_grad():
                outputs = inference_model(**batch)
                probs = torch.softmax(outputs.logits, dim=-1)
                probabilities.append(probs)

        probabilities = torch.stack(probabilities)          # [S, B, C]
        mean_probs = probabilities.mean(dim=0)              # [B, C]
        var_probs = probabilities.var(dim=0)                # [B, C]
        predictions = mean_probs.argmax(dim=-1)

        if uncertainty_measure == "mi":
            entropy_mean = -torch.sum(mean_probs * torch.log(mean_probs + 1e-10), dim=-1)
            entropy_samples = -torch.sum(
                probabilities * torch.log(probabilities + 1e-10), dim=-1).mean(dim=0)
            uncertainties = entropy_mean - entropy_samples
        elif uncertainty_measure == "kl":
            kl_divergences = []
            for i in range(num_samples):
                kl_div = torch.sum(
                    probabilities[i] * (torch.log(probabilities[i] + 1e-10)
                                        - torch.log(mean_probs + 1e-10)), dim=-1)
                kl_divergences.append(kl_div)
            uncertainties = torch.stack(kl_divergences).mean(dim=0)
        elif uncertainty_measure == "variance":
            uncertainties = probabilities.var(dim=0).sum(dim=-1)
        else:
            raise ValueError(f"Unknown uncertainty_measure: {uncertainty_measure}")

        all_uncertainties.append(uncertainties)
        all_predictions.append(predictions)
        all_labels.append(batch["labels"])

    all_predictions = torch.cat(all_predictions)
    all_labels = torch.cat(all_labels)
    all_uncertainties = torch.cat(all_uncertainties)

    if rejection_plot:
        os.makedirs(output_dir, exist_ok=True)
        rejection_ratios = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        rejection_accuracies = []

        for rejection_threshold in rejection_ratios:
            threshold = torch.quantile(all_uncertainties, 1 - rejection_threshold)
            keep_mask = all_uncertainties <= threshold
            filtered_predictions = all_predictions[keep_mask]
            filtered_labels = all_labels[keep_mask]

            accuracy = accuracy_score(filtered_labels.cpu().numpy(),
                                      filtered_predictions.cpu().numpy())
            rejection_accuracies.append(accuracy)
            print(f"After rejecting top {100 * rejection_threshold}% uncertain samples: "
                  f"accuracy={accuracy:.6f}")

        x_values = [100 * ratio for ratio in rejection_ratios]
        plt.figure(figsize=(8, 6))
        plt.plot(x_values, rejection_accuracies, marker="o", markersize=10, linewidth=3)
        plt.xlabel("Rejection Percentage (%)", fontsize=20, fontweight="bold")
        plt.ylabel("Accuracy", fontsize=20, fontweight="bold")
        plt.title(f"Accuracy Rejection Curve on {tag}", fontsize=22, fontweight="bold")
        plt.margins(x=0.01, y=0.01)
        plt.subplots_adjust(left=0.15, right=0.95, bottom=0.15, top=0.9)
        plt.xticks(fontsize=18, fontweight="bold")
        plt.yticks(fontsize=18, fontweight="bold")
        plt.grid(True)
        plt.tight_layout()

        csv_filename = os.path.join(output_dir, f"accuracy_vs_rejection_{tag}.csv")
        pd.DataFrame({"Rejection Percentage (%)": x_values,
                      "Accuracy": rejection_accuracies}).to_csv(csv_filename, index=False)
        plt.savefig(os.path.join(output_dir, f"accuracy_vs_rejection_{tag}.svg"),
                    format="svg", dpi=300)
        plt.close()

    print(compute_metrics_cls((all_predictions.cpu().numpy(), all_labels.cpu().numpy())))


if __name__ == "__main__":
    import argparse

    import adapters
    from transformers import (AutoModelForMultipleChoice,
                              AutoModelForSequenceClassification,
                              AutoTokenizer, DataCollatorWithPadding)

    from load_data import Ag_news_cls, New_imdb, load_CSQA, load_SST2
    from train import DataCollatorForMultipleChoice
    from paths import add_path_args, resolve_path, default_adapter_path

    parser = argparse.ArgumentParser(description="Bayesian evaluation + rejection curve.")
    add_path_args(parser)
    parser.add_argument("--dataset", default="sst2", choices=["sst2", "imdb", "agnews", "csqa"])
    parser.add_argument("--base_model", default="roberta-base")
    parser.add_argument("--adapter_path", default="",
                        help="Trained adapter directory (defaults to the train.py output).")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--output_subdir", default="rejection")
    args = parser.parse_args()

    base_model = resolve_path(args.model_root, args.base_model)
    data_path = resolve_path(args.data_root, args.dataset)
    adapter_path = args.adapter_path or default_adapter_path(args.output_root, args.dataset)
    output_dir = os.path.join(args.output_root, args.output_subdir, args.dataset)
    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, model_max_length=512, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = (tokenizer.eos_token or tokenizer.sep_token or tokenizer.cls_token)

    num_labels_map = {"sst2": 2, "imdb": 2, "agnews": 4, "csqa": 5}
    loader_map = {"sst2": load_SST2, "imdb": New_imdb, "agnews": Ag_news_cls, "csqa": load_CSQA}
    dataset_obj = loader_map[args.dataset](data_path, tokenizer)
    test_dataset = dataset_obj.load_data()[-1]

    if args.dataset == "csqa":
        model = AutoModelForMultipleChoice.from_pretrained(base_model, num_labels=num_labels_map[args.dataset])
        collator = DataCollatorForMultipleChoice(tokenizer=tokenizer)
    else:
        id2label = dataset_obj.id2label() if hasattr(dataset_obj, "id2label") else None
        model = AutoModelForSequenceClassification.from_pretrained(
            base_model, num_labels=num_labels_map[args.dataset], id2label=id2label)
        collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    adapters.init(model)
    adapter_name = model.load_adapter(adapter_path, with_head=True)
    model.set_active_adapters(adapter_name)
    # model.load_adapter(adapter_path, with_head=True)

    evaluate_model_bayes(
        inference_model=model,
        dataset=test_dataset,
        num_samples=args.num_samples,
        uncertainty_measure="variance",
        rejection_plot=True,
        data_collator=collator,
        output_dir=output_dir,
        tag=args.dataset.upper(),
    )
