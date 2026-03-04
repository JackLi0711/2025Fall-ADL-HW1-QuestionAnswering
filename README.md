# Model Training and Inference for Question Answering

This repository provides scripts for fine-tuning models on paragraph selection and span selection tasks, followed by inference on test data.

## Prerequisites
- Python 3.10
- Required libraries: Install dependencies via `pip install -r requirements.txt`.
- Ensure the dataset and model checkpoints are available (see Inference section).

## Training
Follow these steps to fine-tune the models:

1. **Download Dataset and Models**:
   - Download the necessary dataset, fine-tuned models, and tokenizers:
     ```bash
     bash download.sh
     ```

2. **Paragraph Selection Training**:
   - Run the training script for paragraph selection:
     ```bash
     python paragraph_selection__run_swag_no_trainer.py
     ```
   - This script fine-tunes the model on the multiple-choices task.

3. **Span Selection Training**:
   - Run the training script for span selection:
     ```bash
     python span_selection__run_qa_no_trainer.py
     ```
   - This script fine-tunes the model on the question-answering task, typically after paragraph selection.

Note: Ensure all the data (traing, validaiton and testing) is placed in the appropriate directory before running the scripts. And you can find the training results in the designated output directory. 

## Inference
To perform inference on test data:

1. **Download Dataset and Models**:
   - Download the necessary dataset, fine-tuned models, and tokenizers:
     ```bash
     bash download.sh
     ```

2. **Run Inference**:
   - Execute the inference pipeline with paths to context.json, test.json, and the output prediction.csv:
     ```bash
     bash ./run.sh /path/to/context.json /path/to/test.json /path/to/pred/prediction.csv
     ```
   - Example with default paths:
     ```bash
     bash ./run.sh ./data/context.json ./data/test.json ./prediction.csv
     ```

This will generate the prediction file of test data in CSV format.
