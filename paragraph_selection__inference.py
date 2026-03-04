import argparse
import json
import logging
import math
import os
import random
from itertools import chain
from pathlib import Path
import pandas as pd
import numpy as np

import datasets
import evaluate
import torch
from copy import deepcopy
from datetime import datetime
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from datasets import load_dataset
from huggingface_hub import HfApi
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_MAPPING,
    AutoConfig,
    AutoModelForMultipleChoice,
    AutoTokenizer,
    DataCollatorForMultipleChoice,
    SchedulerType,
    default_data_collator,
    get_scheduler,
)
from transformers.utils import check_min_version, send_example_telemetry


test_data_path = "./Data/test.json"
ckpt_dir = "./Result/paragraph_selection/test"  # 2025_09_27__17_15_38__pert_mrc__MaxSeqLen512_TrainBatchSize1_EvalBatchSize1_GradAccuStep2_LR3e-5_Epoch1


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

    # Load model, tokenizer and training args
    model = AutoModelForMultipleChoice.from_pretrained(ckpt_dir)
    model.eval()
    logger.info(f"Model loaded from {ckpt_dir}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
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

    # Load test data
    # logger.info(f"Loading test data from {test_data_path}\n\n")
    # test_data = load_test_data(test_data_path)

    data_files = {}
    data_files["test"] = test_data_path
    extension = test_data_path.split(".")[-1]
    raw_dataset = load_dataset(extension, data_files=data_files)

    # Load the paragraph texts from context.json
    with open("./Data/context.json", "r", encoding="utf-8") as f:
        paragraphs = json.load(f)  # List: ["paragraph_0", "paragraph_1", ...]

    padding = "max_length" if training_args["pad_to_max_length"] else False

    def preprocess_function(examples):
        # Extract questions and paragraphs
        questions = examples["question"]
        paragraph_texts = [
            [paragraphs[p_idx] for p_idx in examples["paragraphs"][q_idx]] for q_idx in range(len(questions))
        ]
        labels = examples["relevant"] if "relevant" in examples else [-1] * len(questions)  # Dummy labels if not present

        # Create pairs: question + each paragraph
        first_sentences = [[question] * 4 for question in questions]
        second_sentences = paragraph_texts

        # Flatten out
        first_sentences = list(chain(*first_sentences))
        second_sentences = list(chain(*second_sentences))

        # Tokenize
        tokenized_examples = tokenizer(
            first_sentences,
            second_sentences,
            max_length=training_args["max_seq_length"],
            padding=padding,
            truncation=True,
        )
        # Un-flatten
        tokenized_inputs = {k: [v[i : i + 4] for i in range(0, len(v), 4)] for k, v in tokenized_examples.items()}
        tokenized_inputs["labels"] = labels
        
        return tokenized_inputs

    with accelerator.main_process_first():
        processed_dataset = raw_dataset.map(
            preprocess_function, 
            batched=True, 
            remove_columns=raw_dataset["test"].column_names
        )
    test_dataset = processed_dataset["test"]

    # DataLoaders creation
    if training_args["pad_to_max_length"]:
        data_collator = default_data_collator
    else:
        if accelerator.mixed_precision == "fp8":
            pad_to_multiple_of = 16
        elif accelerator.mixed_precision != "no":
            pad_to_multiple_of = 8
        else:
            pad_to_multiple_of = None
        data_collator = DataCollatorForMultipleChoice(
            tokenizer, 
            pad_to_multiple_of=pad_to_multiple_of, 
            return_tensors="pt"
        )
    test_dataloader = DataLoader(test_dataset, collate_fn=data_collator, batch_size=training_args["per_device_eval_batch_size"])

    # Prepare everything with our accelerator
    model, test_dataloader = accelerator.prepare(model, test_dataloader)
    
    gathered_indices = []
    gathered_preds = []
    global_bs = 0
    for step, batch in enumerate(tqdm(test_dataloader)):
        # keep example indices then remove from batch before forward
        example_idx = batch.get("example_idx")
        if example_idx is not None:
            # example_idx = example_idx.to(accelerator.device)
            del batch["example_idx"]
        
        # ensure we do not pass dummy labels during inference
        if "labels" in batch:
            del batch["labels"]
        
        # move all tensors in batch to the correct device
        # for k, v in list(batch.items()):
        #     if isinstance(v, torch.Tensor):
        #         batch[k] = v.to(accelerator.device)
        
        with torch.no_grad():
            outputs = model(**batch)
        predictions = outputs.logits.argmax(dim=-1)
        
        # gather across processes
        if example_idx is None:
            local_bs = predictions.shape[0]
            example_idx = torch.arange(global_bs, global_bs+local_bs, device=predictions.device)
            global_bs += local_bs
        
        predictions = accelerator.gather(predictions)
        example_idx = accelerator.gather(example_idx)
        gathered_preds.append(predictions.cpu())
        gathered_indices.append(example_idx.cpu())

    if accelerator.is_main_process:
        all_idx = np.concatenate([t.numpy() for t in gathered_indices], axis=0).tolist()
        all_pred_pos = np.concatenate([t.numpy() for t in gathered_preds], axis=0).tolist()
        
        # sort by original index to have deterministic order
        pairs = sorted(zip(all_idx, all_pred_pos), key=lambda x: x[0])
        outputs_json = []
        test_split_raw = raw_dataset["test"]
        for idx, pos in pairs:
            try:
                example = test_split_raw[int(idx)]
                pred_relevant = example["paragraphs"][int(pos)]
                outputs_json.append({
                    "id": example["id"],
                    "question": example["question"],
                    "relevant": pred_relevant,
                    # Dummy answer field for compatibility
                    "answer": {
                        "text": [""], 
                        "start": [0]
                    }
                })
            except Exception:
                continue
            logger.info(f"ID: {example['id']}")
            logger.info(f"Question: {example['question']}")
            logger.info(f"Predicted: {paragraphs[pred_relevant]}\n")
    
    """
    predictions = []
    with torch.no_grad():
        for example in tqdm(test_data, desc="Running inference"):
            num_choices = 4
            question_id = example["id"]
            question = example["question"]
            paragraphs = [example[f"paragraph_{i}"] for i in range(num_choices)]
            
            # Prepare input for this question
            first_sentences = [question] * num_choices
            second_sentences = paragraphs
            padding = "max_length" if training_args["pad_to_max_length"] else False

            # Tokenize
            inputs = tokenizer(
                first_sentences,
                second_sentences,
                max_length=training_args["max_seq_length"],
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            
            # Move inputs to device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Reshape inputs for multiple choice format
            batch_size = 1            
            reshaped_inputs = {}
            for key, value in inputs.items():
                reshaped_inputs[key] = value.view(batch_size, num_choices, -1)

            # Run inference and get prediction
            outputs = model(**reshaped_inputs)
            predicted_idx = torch.argmax(outputs.logits, dim=-1).item()
            predicted_paragraph = paragraphs[predicted_idx]
            
            predictions.append({
                "id": question_id,
                "question": question,
                "context": predicted_paragraph, 
                # Dummy answer field for compatibility
                "answers": {
                    "text": [""], 
                    "answer_start": [0]
                }
            })
            logger.info(f"ID: {question_id}")
            logger.info(f"Question: {question}")
            logger.info(f"Predicted Paragraph: {predicted_paragraph}\n")
    """
    
    
    output_path = Path(ckpt_dir) / "test_inference.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(outputs_json, f, ensure_ascii=False, indent=2)  

    logger.info(f"Total predictions: {len(outputs_json)}")
    logger.info(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    main()
