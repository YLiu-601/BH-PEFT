import json
import os
import random

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from scipy.stats import stats

from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error, precision_recall_fscore_support, \
    accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from transformers import RobertaTokenizer
import logging

# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
logger = logging.getLogger(__name__)


# IMDB


class Drug_regression():
    def __init__(self, data_name, tokenizer=None):
        self.train_data_df = pd.read_csv(data_name + '/drugsComTrain_raw.tsv', sep='\t')
        self.eval_data_df = pd.read_csv(data_name + '/drugsComTest_raw.tsv', sep='\t')
        self.tokenizer = tokenizer

    def preprocess(self, examples):
        tokenized = self.tokenizer(examples['content'], truncation=True, padding=True)
        tokenized['labels'] = examples['normalized_score']
        # del examples['normalized_score']
        return tokenized

    def load_data(self, test=False):

        scaler = StandardScaler()

        self.train_data_df = self.train_data_df.drop(
            columns=['Unnamed: 0', 'drugName', 'condition', 'date', 'usefulCount'])
        self.eval_data_df = self.eval_data_df.drop(
            columns=['Unnamed: 0', 'drugName', 'condition', 'date', 'usefulCount'])

        self.train_data_df.rename(columns={'rating': 'normalized_score'}, inplace=True)
        # df['normalized_score'] = df['rating']
        self.train_data_df.rename(columns={'review': 'content'}, inplace=True)
        # df['content'] = df['body']
        self.eval_data_df.rename(columns={'rating': 'normalized_score'}, inplace=True)
        # df['normalized_score'] = df['rating']
        self.eval_data_df.rename(columns={'review': 'content'}, inplace=True)

        train_scores = self.train_data_df[['normalized_score']]
        scaler.fit(train_scores)

        self.train_data_df['normalized_score'] = scaler.transform(self.train_data_df[['normalized_score']])
        self.eval_data_df['normalized_score'] = scaler.transform(self.eval_data_df[['normalized_score']])

        val_df, test_df = train_test_split(self.eval_data_df, test_size=0.5, random_state=42)

        train_dataset = Dataset.from_pandas(self.train_data_df)
        val_dataset = Dataset.from_pandas(val_df)
        test_dataset = Dataset.from_pandas(test_df)
        if not test:

            train_dataset = train_dataset.map(self.preprocess, batched=True,
                                              remove_columns=["content", "normalized_score"])
            val_dataset = val_dataset.map(self.preprocess, batched=True,
                                          remove_columns=["content", "normalized_score", '__index_level_0__'])
            test_dataset = test_dataset.map(self.preprocess, batched=True,
                                            remove_columns=["content", "normalized_score", '__index_level_0__'])
        else:
            test_dataset = test_dataset.map(self.preprocess, batched=True,
                                            remove_columns=["content", "normalized_score", '__index_level_0__'])
            return test_dataset

        return train_dataset, val_dataset, test_dataset


class Ag_news_cls():
    def __init__(self, data_name, tokenizer=None):
        self.dataset = load_dataset(data_name)
        self.tokenizer = tokenizer

    def preprocess(self, examples):
        tokenized = self.tokenizer(examples['text'], truncation=True, padding=True)
        return tokenized

    def load_data(self, test=False):
        tokenized_dataset = self.dataset.map(self.preprocess, batched=True, remove_columns=["text"])
        tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
        train_dataset = tokenized_dataset['train']
        eval_dataset = tokenized_dataset['test'].shard(num_shards=2, index=0)
        test_dataset = tokenized_dataset['test'].shard(num_shards=2, index=1)

        return train_dataset, eval_dataset, test_dataset

    def id2label(self):
        num_labels = self.dataset['train'].features['label'].num_classes
        class_names = self.dataset["train"].features["label"].names
        print(f"number of labels: {num_labels}")
        print(f"the labels: {class_names}")

        # Create an id2label mapping
        # We will need this for our classifier.
        id2label = {i: label for i, label in enumerate(class_names)}

        return id2label


class New_imdb():
    def __init__(self, data_name, tokenizer=None):
        self.dataset = load_dataset(data_name)
        self.tokenizer = tokenizer

    def preprocess(self, examples):
        tokenized = self.tokenizer(examples['text'], truncation=True, padding=True, )
        return tokenized

    def load_data(self, test=False):
        tokenized_dataset = self.dataset.map(self.preprocess, batched=True, remove_columns=["text"])
        tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
        train_dataset = tokenized_dataset['train']
        eval_dataset = tokenized_dataset['test'].shard(num_shards=2, index=0)
        test_dataset = tokenized_dataset['test'].shard(num_shards=2, index=1)

        return train_dataset, eval_dataset, test_dataset

    def id2label(self):
        num_labels = self.dataset['train'].features['label'].num_classes
        class_names = self.dataset["train"].features["label"].names
        print(f"number of labels: {num_labels}")
        print(f"the labels: {class_names}")

        # Create an id2label mapping
        # We will need this for our classifier.
        id2label = {i: label for i, label in enumerate(class_names)}

        return id2label


def compute_metrics_regression(eval_pred):
    labels = eval_pred.label_ids
    preds = eval_pred.predictions.squeeze()

    rmse = mean_squared_error(labels, preds, squared=False)

    mse = mean_squared_error(labels, preds)

    mae = mean_absolute_error(labels, preds)

    r2 = r2_score(labels, preds)

    return {
        "rmse": rmse,
        "mse": mse,
        "mae": mae,
        "r2": r2,
    }


def compute_metrics_cls(eval_pred):
    logits, labels = eval_pred
    # =========================================================
    predictions = logits
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    acc = accuracy_score(labels, predictions)
    # print(acc, precision, recall, f1)
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }


class load_SST2():
    def __init__(self, data_name, tokenizer=None):
        dataset = load_dataset(data_name)
        self.trainDataset = dataset['train']
        self.validation_Dataset = dataset['validation']
        # The standard GLUE SST2 test split is unlabeled; fall back to validation.
        num_labels = self.trainDataset.features['label'].num_classes  # 2
        if 'test' in dataset and "label" in dataset['test'].features:
            test_labels = dataset['test']['label']
            if all(0 <= l < num_labels for l in test_labels):
                self.test_Dataset = dataset['test']
            else:
                logger.warning(
                    "SST-2 test split has invalid labels (e.g., -1, unlabeled); "
                    "falling back to validation split as test."
                )
                self.test_Dataset = self.validation_Dataset
        # if 'test' in dataset and "label" in dataset['test'].features:
        #     self.test_Dataset = dataset['test']
        else:
            self.test_Dataset = self.validation_Dataset
        self.tokenizer = tokenizer

    def preprocess(self, batch):
        tokenized = self.tokenizer(batch['sentence'], truncation=True, padding=True)
        return tokenized

    def load_data(self, test=False):

        trainDataset = self.trainDataset.map(self.preprocess, batched=True)
        validation_Dataset = self.validation_Dataset.map(self.preprocess, batched=True)
        test_Dataset = self.test_Dataset.map(self.preprocess, batched=True)

        trainDataset = trainDataset.rename_column("label", "labels")
        validation_Dataset = validation_Dataset.rename_column("label", "labels")
        test_Dataset = test_Dataset.rename_column("label", "labels")

        trainDataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
        validation_Dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
        test_Dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

        return trainDataset, validation_Dataset, test_Dataset

    def id2label(self):
        num_labels = self.trainDataset.features['label'].num_classes
        class_names = self.trainDataset.features["label"].names
        print(f"number of labels: {num_labels}")
        print(f"the labels: {class_names}")

        # Create an id2label mapping
        # We will need this for our classifier.
        id2label = {i: label for i, label in enumerate(class_names)}

        return id2label


import random
import copy
import numpy as np
from datasets import load_dataset


class load_SST2_split():
    def __init__(self, data_name, tokenizer=None):
        # self.dataset = load_dataset(data_name,split=['train', 'validation','test'])
        self.trainDataset, self.validation_Dataset, self.test_Dataset = load_dataset(data_name,
                                                                                     split=['train', 'validation',
                                                                                            'test'])
        self.tokenizer = tokenizer

    def preprocess(self, batch):
        tokenized = self.tokenizer(batch['sentence'], truncation=True, padding=True)
        return tokenized

    def load_data(self, test=False, train_index=0):
        self.trainDataset = self.trainDataset.select(range(0, 20000))
        trainDataset = self.trainDataset.map(self.preprocess, batched=True)
        validation_Dataset = self.validation_Dataset.map(self.preprocess, batched=True)
        test_Dataset = self.test_Dataset.map(self.preprocess, batched=True)

        trainDataset = trainDataset.rename_column("label", "labels")
        validation_Dataset = validation_Dataset.rename_column("label", "labels")
        test_Dataset = test_Dataset.rename_column("label", "labels")

        trainDataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
        validation_Dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
        test_Dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

        return trainDataset, validation_Dataset, test_Dataset

    def load_data2(self, test=False, train_index=0,
                   round_sizes=[10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240], replay_ratios=None):
        """
        Arguments:
        - train_index: current round (0-based)
        - round_sizes: number of new samples per round (geometric by default)
        - replay_ratios: fraction of historical round i to replay (length equals train_index)
        """

        if replay_ratios is None:
            replay_ratios = [0.2] * train_index

        cumulative_sizes = [sum(round_sizes[:i]) for i in range(len(round_sizes))]

        current_start = cumulative_sizes[train_index]
        current_end = cumulative_sizes[train_index + 1]

        selected_indices = list(range(current_start, current_end))

        for i in range(train_index):
            hist_start = cumulative_sizes[i]
            hist_end = cumulative_sizes[i + 1]
            hist_indices = list(range(hist_start, hist_end))

            num_samples = int(replay_ratios[i] * len(hist_indices))
            sampled = random.sample(hist_indices, num_samples)
            selected_indices.extend(sampled)

        trainDataset = self.trainDataset.select(selected_indices)

        trainDataset = trainDataset.map(self.preprocess, batched=True)
        validation_Dataset = self.validation_Dataset.map(self.preprocess, batched=True)
        test_Dataset = self.test_Dataset.map(self.preprocess, batched=True)

        trainDataset = trainDataset.rename_column("label", "labels")
        validation_Dataset = validation_Dataset.rename_column("label", "labels")
        test_Dataset = test_Dataset.rename_column("label", "labels")

        trainDataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
        validation_Dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
        test_Dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

        return trainDataset, validation_Dataset, test_Dataset

    import random

    import random

    def load_data_dyn(
            self,
            test=False,
            train_index=0,
            round_sizes=[10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240],
            replay_ratios=None,
            history_mode="current_only",  # "current_only" | "replay" | "cumulative" | "experience_replay"
            er_buffer_size=500,
            er_sample_strategy="random",
            shuffle_selected=True,
    ):
        """
        Arguments:
        - train_index: current round (0-based)
        - round_sizes: number of new samples per round
        - replay_ratios: sampling fraction for historical round i (length must equal train_index); only used with history_mode="replay"
        - history_mode:
            - "current_only": only the current round's new data (no history) [our method]
            - "replay": full current round + historical rounds sampled by replay_ratios
            - "cumulative": full accumulation from round 0 to the current round
            - "experience_replay": full current round + a fixed-size experience buffer (er_buffer_size)
        - er_buffer_size: capacity of the experience buffer (used with experience_replay)
        - er_sample_strategy: buffer sampling strategy (currently "random")
        - shuffle_selected: whether to shuffle the selected training indices
        """

        # ---------------------------

        # ---------------------------
        valid_modes = ["current_only", "replay", "cumulative", "experience_replay"]
        if history_mode not in valid_modes:
            raise ValueError(f"history_mode must be one of {valid_modes}, got: {history_mode}")

        if train_index < 0:
            raise ValueError(f"train_index must be >= 0, got: {train_index}")

        if train_index >= len(round_sizes):
            raise ValueError(
                f"train_index={train_index} is out of range for round_sizes (max valid value: {len(round_sizes) - 1})"
            )

        if er_buffer_size < 0:
            raise ValueError(f"er_buffer_size must be non-negative, got: {er_buffer_size}")

        if er_sample_strategy not in ["random"]:
            raise ValueError(f"Only er_sample_strategy='random' is supported, got: {er_sample_strategy}")

        # ---------------------------

        # ---------------------------
        cumulative_sizes = [0]
        for s in round_sizes:
            cumulative_sizes.append(cumulative_sizes[-1] + s)

        current_start = cumulative_sizes[train_index]
        current_end = cumulative_sizes[train_index + 1]

        current_indices = list(range(current_start, current_end))

        # ---------------------------

        # ---------------------------
        if history_mode == "current_only":

            selected_indices = current_indices.copy()

        elif history_mode == "cumulative":

            selected_indices = list(range(0, current_end))

        elif history_mode == "replay":

            selected_indices = current_indices.copy()

            if replay_ratios is None:
                replay_ratios = [0.3] * train_index
            else:
                if len(replay_ratios) != train_index:
                    raise ValueError(
                        f"replay_ratios length must equal train_index. Current train_index={train_index}, "
                        f"len(replay_ratios)={len(replay_ratios)}"
                    )

            for i in range(train_index):
                hist_start = cumulative_sizes[i]
                hist_end = cumulative_sizes[i + 1]
                hist_indices = list(range(hist_start, hist_end))

                ratio = replay_ratios[i]
                if ratio < 0:
                    raise ValueError(f"replay_ratios[{i}] must be non-negative, got {ratio}")

                num_samples = int(ratio * len(hist_indices))
                num_samples = min(num_samples, len(hist_indices))

                if num_samples > 0:
                    sampled = random.sample(hist_indices, num_samples)
                    selected_indices.extend(sampled)

        elif history_mode == "experience_replay":

            selected_indices = current_indices.copy()

            history_pool = list(range(0, current_start))

            if len(history_pool) == 0 or er_buffer_size == 0:

                pass
            else:

                buffer_n = min(er_buffer_size, len(history_pool))

                if er_sample_strategy == "random":
                    replay_buffer = random.sample(history_pool, buffer_n)
                else:

                    replay_buffer = random.sample(history_pool, buffer_n)

                selected_indices.extend(replay_buffer)

        else:

            raise ValueError(f"Unknown history_mode: {history_mode}")

        if shuffle_selected:
            random.shuffle(selected_indices)

        # ---------------------------

        # ---------------------------
        trainDataset = self.trainDataset.select(selected_indices)

        # ---------------------------

        # ---------------------------
        trainDataset = trainDataset.map(self.preprocess, batched=True)
        validation_Dataset = self.validation_Dataset.map(self.preprocess, batched=True)
        test_Dataset = self.test_Dataset.map(self.preprocess, batched=True)

        if "label" in trainDataset.column_names:
            trainDataset = trainDataset.rename_column("label", "labels")
        if "label" in validation_Dataset.column_names:
            validation_Dataset = validation_Dataset.rename_column("label", "labels")
        if "label" in test_Dataset.column_names:
            test_Dataset = test_Dataset.rename_column("label", "labels")

        trainDataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
        validation_Dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
        test_Dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

        return trainDataset, validation_Dataset, test_Dataset

    def id2label(self):
        num_labels = self.trainDataset.features['label'].num_classes
        class_names = self.trainDataset.features["label"].names
        print(f"number of labels: {num_labels}")
        print(f"the labels: {class_names}")

        # Create an id2label mapping
        # We will need this for our classifier.
        id2label = {i: label for i, label in enumerate(class_names)}

        return id2label


class load_CSQA():
    def __init__(self, data_name, tokenizer=None):
        self.data = load_dataset(data_name)
        self.tokenizer = tokenizer

    def process_choices(self, choices_dict):
        """
            Parse the OpenBookQA choices field and extract option texts and labels.
            """
        all_labels = []
        all_texts = []

        for choices in choices_dict:
            labels = choices["label"]  # ['A', 'B', 'C', 'D']
            texts = choices["text"]  # ["straw", "Glass", "Candle", "mailing tube"]
            all_labels.append(labels)
            all_texts.append(texts)

        return all_labels, all_texts

    def preprocess_function(self, examples):
        """
        Process OpenBookQA data:
        1. split the choices
        2. concatenate question + option
        3. tokenize
        """

        all_labels, all_texts = self.process_choices(examples["choices"])

        first_sentences = [[q] * len(c) for q, c in zip(examples["question"], all_texts)]
        second_sentences = all_texts

        first_sentences = sum(first_sentences, [])  # Flatten
        second_sentences = sum(second_sentences, [])  # Flatten

        # Tokenizer
        tokenized_examples = self.tokenizer(first_sentences, second_sentences, truncation=True)

        num_choices = len(all_texts[0])
        tokenized_inputs = {k: [v[i:i + num_choices] for i in range(0, len(v), num_choices)] for k, v in
                            tokenized_examples.items()}

        answer_indices = [labels.index(ans) for labels, ans in zip(all_labels, examples["answerKey"])]
        tokenized_inputs["labels"] = answer_indices

        return tokenized_inputs

    def load_data(self, test=False):

        tokenized_train_datasets = self.data['train'].map(self.preprocess_function, batched=True)
        tokenized_val_datasets = self.data['validation'].map(self.preprocess_function, batched=True)
        if 'test' in self.data:
            tokenized_test_datasets = self.data['test'].map(self.preprocess_function, batched=True)
            return tokenized_train_datasets, tokenized_val_datasets, tokenized_test_datasets
        return tokenized_train_datasets, tokenized_val_datasets
