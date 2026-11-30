# -*- coding: utf-8 -*-
"""Shared path configuration for all scripts.

Every entry point accepts ``--data_root``, ``--model_root`` and ``--output_root``.
Paths kept in the model/dataset/adapter registries are *relative*; they are joined
with the matching root, so no script points at an author-specific absolute location.
Absolute values supplied by the user are respected as-is.

Defaults can also be overridden with the environment variables
``BH_PEFT_DATA_ROOT``, ``BH_PEFT_MODEL_ROOT`` and ``BH_PEFT_OUTPUT_ROOT``; by default
they point at ``<repo>/data``, ``<repo>/models`` and ``<repo>/outputs``.
"""

import argparse
import os

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_DIR = os.path.dirname(_SRC_DIR)


def default_data_root():
    return os.environ.get("BH_PEFT_DATA_ROOT", os.path.join(_REPO_DIR, "data"))


def default_model_root():
    return os.environ.get("BH_PEFT_MODEL_ROOT", os.path.join(_REPO_DIR, "models"))


def default_output_root():
    return os.environ.get("BH_PEFT_OUTPUT_ROOT", os.path.join(_REPO_DIR, "outputs"))


def add_path_args(parser):
    parser.add_argument(
        "--data_root", default=default_data_root(),
        help="Root folder of the datasets (see data/README.md).")
    parser.add_argument(
        "--model_root", default=default_model_root(),
        help="Root folder of the HuggingFace backbone checkpoints.")
    parser.add_argument(
        "--output_root", default=default_output_root(),
        help="Root folder for training / evaluation outputs.")
    return parser


def resolve_path(root, path):
    """Join ``path`` to ``root`` unless it is already absolute."""
    if path is None:
        return None
    return path if os.path.isabs(path) else os.path.join(root, path)


def parse_path_args(argv=None, parser=None):
    """Parse only the shared path args and ignore any other CLI arguments."""
    parser = parser or argparse.ArgumentParser(add_help=False)
    add_path_args(parser)
    args, _ = parser.parse_known_args(argv)
    return args


def default_adapter_path(output_root, dataset, model="roberta", seed=42,
                         adapter_type="BH-PEFT", trial=1):
    """Convention used by ``train.py`` when saving the best adapter of a run."""
    run_name = f"{adapter_type}_{dataset}_{model}_seed{seed}"
    return os.path.join(output_root, run_name, f"trial_{trial:03d}", "best_adapter")
