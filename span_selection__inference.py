import argparse
import json
import logging
import math
import os
import random
from pathlib import Path

import datasets
import evaluate
import numpy as np
import pandas as pd
import torch
import csv
from copy import deepcopy
from datetime import datetime
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from datasets import load_dataset
from huggingface_hub import HfApi
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from utils_qa import postprocess_qa_predictions

import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_MAPPING,
    AutoConfig,
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    SchedulerType,
    default_data_collator,
    get_scheduler,
)
from transformers.utils import check_min_version, send_example_telemetry
from transformers.utils.versions import require_version


test_data_path = "./Result/paragraph_selection/test/test_inference.json"  # 2025_09_27__17_15_38__pert_mrc__MaxSeqLen512_TrainBatchSize1_EvalBatchSize1_GradAccuStep2_LR3e-5_Epoch1
ckpt_dir = "./Result/span_selection/test"  # 2025_09_27__17_53_16__pert_mrc__MaxSeqLen512_TrainBatchSize1_EvalBatchSize1_GradAccuStep2_LR3e-5_Epoch1


def main():
    """Main inference function"""
    # logging setup
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger = logging.getLogger(__name__)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    file_handler = logging.FileHandler(Path(ckpt_dir) / "test_inference.log", encoding="utf-8")  # Add encoding for Chinese characters
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Load tokenizer and model from checkpoint
    logger.info(f"Loading model from {ckpt_dir}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForQuestionAnswering.from_pretrained(ckpt_dir)
    with open(os.path.join(ckpt_dir, "training_args.json"), 'r') as f:
        training_args = json.load(f)
    logger.info(f"Training args: {training_args}")

    # Initialize accelerator
    accelerator_log_kwargs = {}
    if training_args["with_tracking"]:
        accelerator_log_kwargs["log_with"] = training_args["report_to"]
        accelerator_log_kwargs["project_dir"] = training_args["output_dir"]
    accelerator = Accelerator(gradient_accumulation_steps=training_args["gradient_accumulation_steps"], **accelerator_log_kwargs)

    if accelerator.is_main_process:
        logger.info(accelerator.state)    
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model.to(device)

    data_files = {}
    data_files["test"] = test_data_path
    extension = test_data_path.split(".")[-1]
    raw_dataset = load_dataset(extension, data_files=data_files)

    # Load the paragraph texts from context.json
    with open("./Data/context.json", 'r', encoding='utf-8') as f:
        paragraphs = json.load(f)  # List: ["paragraph_0", "paragraph_1", ...]

    # Preprocess the datasets to match SQuAD format
    def preprocess_data(example):
        relevant_idx = example["relevant"]
        example["context"] = paragraphs[relevant_idx]
        example["answers"] = {
            "text": [example["answer"]["text"]],
            "answer_start": [example["answer"]["start"]]
        }
        return example
    
    # Apply preprocessing to each split
    for split in raw_dataset.keys():
        raw_dataset[split] = raw_dataset[split].map(preprocess_data, remove_columns=["relevant", "answer"])

    # Preprocessing the datasets.
    column_names = raw_dataset["test"].column_names
    question_column_name = "question" if "question" in column_names else column_names[0]
    context_column_name = "context" if "context" in column_names else column_names[1]
    answer_column_name = "answers" if "answers" in column_names else column_names[2]

    # Padding side determines if we do (question|context) or (context|question).
    pad_on_right = tokenizer.padding_side == "right"

    if training_args["max_seq_length"] > tokenizer.model_max_length:
        logger.warning(
            f"The max_seq_length passed ({training_args['max_seq_length']}) is larger than the maximum length for the "
            f"model ({tokenizer.model_max_length}). Using max_seq_length={tokenizer.model_max_length}."
        )
    max_seq_length = min(training_args["max_seq_length"], tokenizer.model_max_length)

    # Validation preprocessing
    def prepare_validation_features(examples):
        # Some of the questions have lots of whitespace on the left, which is not useful and will make the
        # truncation of the context fail (the tokenized question will take a lots of space). So we remove that
        # left whitespace
        examples[question_column_name] = [q.lstrip() for q in examples[question_column_name]]

        # Tokenize our examples with truncation and maybe padding, but keep the overflows using a stride. This results
        # in one example possible giving several features when a context is long, each of those features having a
        # context that overlaps a bit the context of the previous feature.
        tokenized_examples = tokenizer(
            examples[question_column_name if pad_on_right else context_column_name],
            examples[context_column_name if pad_on_right else question_column_name],
            truncation="only_second" if pad_on_right else "only_first",
            max_length=max_seq_length,
            stride=training_args["doc_stride"],
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length" if training_args["pad_to_max_length"] else False,
        )

        # Since one example might give us several features if it has a long context, we need a map from a feature to
        # its corresponding example. This key gives us just that.
        sample_mapping = tokenized_examples.pop("overflow_to_sample_mapping")

        # For evaluation, we will need to convert our predictions to substrings of the context, so we keep the
        # corresponding example_id and we will store the offset mappings.
        tokenized_examples["example_id"] = []

        for i in range(len(tokenized_examples["input_ids"])):
            # Grab the sequence corresponding to that example (to know what is the context and what is the question).
            sequence_ids = tokenized_examples.sequence_ids(i)
            context_index = 1 if pad_on_right else 0

            # One example can give several spans, this is the index of the example containing this span of text.
            sample_index = sample_mapping[i]
            tokenized_examples["example_id"].append(examples["id"][sample_index])

            # Set to None the offset_mapping that are not part of the context so it's easy to determine if a token
            # position is part of the context or not.
            tokenized_examples["offset_mapping"][i] = [
                (o if sequence_ids[k] == context_index else None)
                for k, o in enumerate(tokenized_examples["offset_mapping"][i])
            ]

        return tokenized_examples

    predict_examples = raw_dataset["test"]
    if training_args["max_predict_samples"] is not None:
        # We will select sample from whole data
        predict_examples = predict_examples.select(range(training_args["max_predict_samples"]))
    # Predict Feature Creation
    with accelerator.main_process_first():
        predict_dataset = predict_examples.map(
            prepare_validation_features,
            batched=True,
            num_proc=training_args["preprocessing_num_workers"],
            remove_columns=column_names,
            load_from_cache_file=not training_args["overwrite_cache"],
            desc="Running tokenizer on prediction dataset",
        )
        if training_args["max_predict_samples"] is not None:
            # During Feature creation dataset samples might increase, we will select required samples again
            predict_dataset = predict_dataset.select(range(training_args["max_predict_samples"]))

    # DataLoaders creation
    if training_args["pad_to_max_length"]:
        # If padding was already done ot max length, we use the default data collator that will just convert everything
        # to tensors.
        data_collator = default_data_collator
    else:
        # Otherwise, `DataCollatorWithPadding` will apply dynamic padding for us (by padding to the maximum length of
        # the samples passed). When using mixed precision, we add `pad_to_multiple_of=8` to pad all tensors to multiple
        # of 8s, which will enable the use of Tensor Cores on NVIDIA hardware with compute capability >= 7.5 (Volta).
        # For fp8, we pad to multiple of 16.
        if accelerator.mixed_precision == "fp8":
            pad_to_multiple_of = 16
        elif accelerator.mixed_precision != "no":
            pad_to_multiple_of = 8
        else:
            pad_to_multiple_of = None
        data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=pad_to_multiple_of)

    predict_dataset_for_model = predict_dataset.remove_columns(["example_id", "offset_mapping"])
    predict_dataloader = DataLoader(predict_dataset_for_model, collate_fn=data_collator, batch_size=training_args["per_device_eval_batch_size"])
    
    # Post-processing
    def post_processing_function(examples, features, predictions, stage="eval"):
        # Post-processing: we match the start logits and end logits to answers in the original context.
        predictions = postprocess_qa_predictions(
            examples=examples,
            features=features,
            predictions=predictions,
            version_2_with_negative=training_args["version_2_with_negative"],
            n_best_size=training_args["n_best_size"],
            max_answer_length=training_args["max_answer_length"],
            null_score_diff_threshold=training_args["null_score_diff_threshold"],
            output_dir=training_args["output_dir"],
            prefix=stage,
        )
        # Format the result to the format the metric expects.
        if training_args["version_2_with_negative"]:
            formatted_predictions = [
                {"id": k, "prediction_text": v, "no_answer_probability": 0.0} for k, v in predictions.items()
            ]
        else:
            formatted_predictions = [{"id": k, "prediction_text": v} for k, v in predictions.items()]

        references = [{"id": ex["id"], "answers": ex[answer_column_name]} for ex in examples]
        
        return EvalPrediction(predictions=formatted_predictions, label_ids=references)

    # Create and fill numpy array of size len_of_validation_data * max_length_of_output_tensor
    def create_and_fill_np_array(start_or_end_logits, dataset, max_len):
        """
        Create and fill numpy array of size len_of_validation_data * max_length_of_output_tensor

        Args:
            start_or_end_logits(:obj:`tensor`):
                This is the output predictions of the model. We can only enter either start or end logits.
            eval_dataset: Evaluation dataset
            max_len(:obj:`int`):
                The maximum length of the output tensor. ( See the model.eval() part for more details )
        """

        step = 0
        # create a numpy array and fill it with -100.
        logits_concat = np.full((len(dataset), max_len), -100, dtype=np.float64)
        # Now since we have create an array now we will populate it with the outputs gathered using accelerator.gather_for_metrics
        for i, output_logit in enumerate(start_or_end_logits):  # populate columns
            # We have to fill it such that we have to take the whole tensor and replace it on the newly created array
            # And after every iteration we have to change the step

            batch_size = output_logit.shape[0]
            cols = output_logit.shape[1]

            if step + batch_size < len(dataset):
                logits_concat[step : step + batch_size, :cols] = output_logit
            else:
                logits_concat[step:, :cols] = output_logit[: len(dataset) - step]

            step += batch_size

        return logits_concat

    # Prepare everything with our accelerator
    model, predict_dataloader,  = accelerator.prepare(model, predict_dataloader)

    logger.info("***** Running Prediction *****")
    logger.info(f"  Num examples = {len(predict_dataset)}")
    logger.info(f"  Batch size = {training_args['per_device_eval_batch_size']}")

    all_start_logits = []
    all_end_logits = []
    model.eval()
    for step, batch in enumerate(predict_dataloader):
        with torch.no_grad():
            outputs = model(**batch)
            start_logits = outputs.start_logits
            end_logits = outputs.end_logits

            if not training_args["pad_to_max_length"]:  # necessary to pad predictions and labels for being gathered
                start_logits = accelerator.pad_across_processes(start_logits, dim=1, pad_index=-100)
                end_logits = accelerator.pad_across_processes(end_logits, dim=1, pad_index=-100)

            all_start_logits.append(accelerator.gather_for_metrics(start_logits).cpu().numpy())
            all_end_logits.append(accelerator.gather_for_metrics(end_logits).cpu().numpy())

    max_len = max([x.shape[1] for x in all_start_logits])  # Get the max_length of the tensor
    # concatenate the numpy array
    start_logits_concat = create_and_fill_np_array(all_start_logits, predict_dataset, max_len)
    end_logits_concat = create_and_fill_np_array(all_end_logits, predict_dataset, max_len)

    # delete the list of numpy arrays
    del all_start_logits
    del all_end_logits

    outputs_numpy = (start_logits_concat, end_logits_concat)
    prediction = post_processing_function(predict_examples, predict_dataset, outputs_numpy)

    # Post-process to raw text predictions (no labels on test, so don't compute metrics)
    preds_dict = postprocess_qa_predictions(
        examples=predict_examples,
        features=predict_dataset,
        predictions=outputs_numpy,
        version_2_with_negative=training_args["version_2_with_negative"],
        n_best_size=training_args["n_best_size"],
        max_answer_length=training_args["max_answer_length"],
        null_score_diff_threshold=training_args["null_score_diff_threshold"],
        output_dir=training_args["output_dir"],
        prefix="test",
    )
    
    # Output to CSV
    output_path = Path(ckpt_dir) / "test_inference.csv"
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        for idx, (k, v) in enumerate(preds_dict.items()):
            writer.writerow([k, v])

            example = predict_examples[idx]
            id = example["id"]
            question = example["question"]
            logger.info(f"ID: {id}")
            logger.info(f"Question: {question}")
            logger.info(f"Prediction: {v}\n")

    logger.info(f"Total predictions: {len(preds_dict)}")
    logger.info(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    main()
