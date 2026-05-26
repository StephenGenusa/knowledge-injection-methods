# Knowledge Infusion Project Documentation

This document provides a comprehensive guide to the scripts, augmentation utilities, and evaluation tasks found in this repository. The project focuses on knowledge infusion into Language Models (LMs), including data augmentation techniques (Instruction Pretrain, Paraphrasing, Rephrasing) and Retrieval-Augmented Generation (RAG) evaluation setups.

## Structure

This repository contains:

- `augmentation/`: scripts to generate synthetic augmentations
- `custom_tasks/`: custom tasks for LM Eval Harness modified to use RAG within the pipeline
- `exp/`: scripts to run the train and evaluation pipeline
- `outputs/`: generated outputs, including answers, evaluations, and control set runs
- `plots/`: scripts to generate plots from data in the `outputs/` folder
- `scripts/`: scripts to train, generate answers and evaluate the models

## Table of Contents

- [Prerequisites & Setup](#prerequisites--setup)
- [Dataset Requirements](#dataset-requirements)
- [Scripts](#scripts)
  - [Training](#training)
  - [Generation & Evaluation](#generation--evaluation)
  - [Utilities](#utilities)
- [Data Augmentation](#data-augmentation)
  - [Instruction Pretrain](#instruction-pretrain)
  - [Paraphrasing & Rephrasing](#paraphrasing--rephrasing)
  - [Augmentation Utilities](#augmentation-utilities)
- [Custom Evaluation Tasks (RAG)](#custom-evaluation-tasks-rag)
  - [Task Configurations](#task-configurations)
  - [Task Utilities](#task-utilities)

---

## Prerequisites & Setup

### Hardware Requirements
*   **GPU Architecture:** The training script (`scripts/train.py`) uses Flash Attention 2 (`attn_implementation="flash_attention_2"`) and BFloat16 precision. **This requires an Ampere architecture GPU or newer** (e.g., NVIDIA A100, RTX 30xx, RTX 40xx). It will fail on older GPUs like V100s or T4s.

### Installation

```console
pip install -r requirements.txt
```

If you want to run training, install these additional requirements:

```console
pip install wheel  # Optional, might be required to install Flash Attention
pip install flash-attn --no-build-isolation
pip install liger-kernel trl sentencepiece protobuf
```

Beyond standard libraries like `torch` and `transformers`, this project relies on several specific dependencies. Install them via pip:

```bash
pip install vllm bm25s PyStemmer llama-index trl lm-eval
```

> **Note on `vllm`:** This library has strict CUDA version requirements. Ensure your CUDA toolkit matches the `vllm` version specified in their documentation.

---

## Dataset Requirements

The scripts expect specific dataset schemas. If you are using custom datasets, ensure they match these formats exactly.

### For Training & Augmentation
**Dataset:** `hugo/knowledge-injection-1` (or your custom dataset)
*   **Config:** `default`
*   **Required Columns:**
    *   `text` (string): The raw text content.

### For Generation & Evaluation
**Dataset:** `hugo/news-corpus-1` (or your custom dataset)
*   **Required Columns:**
    *   `question` (string): The question to answer.
    *   `answer` (string): The ground-truth answer.
    *   `context` (string): The ground-truth context (used for "oracle" mode).
    *   `year` (int or string): **Crucial**. The `evaluate-answers.py` script calculates accuracy metrics split by "old" (year $\le$ 2022) and "new" (year $>$ 2022) data.

### For RAG Evaluation Tasks
**Corpus:** Used in `custom_tasks/utils.py`
*   The BM25 retriever filters the dataset for `example['year'] in ['2023', '2024']`. If you adapt the evaluation tasks to a different corpus, ensure the year column contains these specific string values, or modify the filtering logic in `utils.py`.

---

## Scripts

### Training

#### `scripts/train.py`

This script is used for Supervised Fine-Tuning (SFT) of a Causal Language Model using the `trl` library. It supports modern training optimizations like Flash Attention 2 and BFloat16 precision.

**Usage:**
```bash
python scripts/train.py \
    --model_name_or_path meta-llama/Llama-2-7b-chat-hf \
    --dataset_name hugo/knowledge-injection-1 \
    --dataset_config_name default \
    --max_seq_length 4096 \
    --output_dir ./results
```

**Key Arguments:**
*   `model_name_or_path`: Hugging Face model identifier or local path.
*   `dataset_name`: The dataset to train on (must be loadable via `datasets`).
*   `dataset_config_name`: The configuration name for the dataset.
*   It also accepts all standard `SFTConfig` arguments (e.g., `per_device_train_batch_size`, `gradient_accumulation_steps`).

### Generation & Evaluation

#### `scripts/generate-answers.py`

Generates answers to questions using a specified model. It supports context injection via RAG (Retrieval-Augmented Generation) using BM25 retrieval, allowing evaluation of "oracle" context, "top 1" retrieved context, or "top 5" retrieved chunks.

> ⚠️ **Model Compatibility:** This script requires a model with a `chat_template` defined in its tokenizer. You **must** use an instruct/chat-tuned model (e.g., `Llama-2-7b-chat-hf`), not a base model (e.g., `Llama-2-7b-hf`), or the script will raise a `ValueError`.

**Usage:**
```bash
python scripts/generate-answers.py \
    --model_name ./my_model \
    --output answers.jsonl \
    --dataset_name hugo/news-corpus-1 \
    --context top5 \
    --max_new_tokens 100
```

**Key Arguments:**
*   `--model_name`: Name or path of the model.
*   `--output`: Path for the output JSONL file.
*   `--dataset_name`: Dataset containing questions and contexts.
*   `--context`: Strategy for context injection.
    *   `oracle`: Uses the ground-truth context provided in the dataset.
    *   `top1`: Retrieves the top 1 document using BM25.
    *   `top5`: Retrieves the top 5 chunks using BM25.

#### `scripts/evaluate-answers.py`

Evaluates generated answers against ground truth using an LLM-as-a-judge (e.g., GPT-4o). It compares the model's answer to the expected answer and outputs a "yes/no" verdict. It also calculates accuracy metrics split by "old" (year $\le$ 2022) and "new" (year $>$ 2022) data.

**Usage:**
```bash
python scripts/evaluate-answers.py \
    --generations answers.jsonl \
    --output judged_results.jsonl \
    --api_key $OPENAI_API_KEY \
    --judge gpt-4o
```

**Key Arguments:**
*   `--generations`: Path to the JSONL file produced by `generate-answers.py` (must contain `question`, `answer_true`, `answer_model`, `year`).
*   `--output`: Path to save the judged results.
*   `--api_key`: OpenAI API key.
*   `--judge`: The model used for judging (default: `gpt-4o-2024-08-06`).

### Utilities

#### `scripts/count-tokens.py`

A simple utility to count the total number of tokens and statistics (average, max) for a given dataset using a specified tokenizer.

**Usage:**
```bash
python scripts/count-tokens.py \
    --dataset_name hugo/knowledge-injection-1 \
    --tokenizer meta-llama/Llama-2-7b-chat-hf
```

#### `scripts/read-lm-eval-results.py`

Reads output files from the `lm-evaluation-harness` and prints the average accuracy (`acc,none`) across all tasks.

**Usage:**
```bash
python scripts/read-lm-eval-results.py path/to/results_dir_or_file
```

---

## Data Augmentation

### Instruction Pretrain

#### `augmentation/augment-instructions.py`

This script implements the **Instruction Pretrain** technique. It uses a pre-trained "Instruction Synthesizer" model (`instruction-pretrain/instruction-synthesizer`) via VLLM to generate reading comprehension-style instruction data from raw text.

> ⚠️ **Execution Context:** This script imports `utils.read_compre`. You **must** run this script from inside the `augmentation/` directory, otherwise the import will fail:
> `cd augmentation && python augment-instructions.py ...`

> ⚠️ **Model Constraints:** The synthesizer model is hardcoded because the parsing logic in `utils/read_compre.py` expects the specific output tags (`<CON>`, `<QUE>`, `<ANS>`) generated by this exact model. Swapping the model requires rewriting the parsing logic.

**Usage:**
```bash
python augmentation/augment-instructions.py \
    --dataset_name hugo/knowledge-injection-1 \
    --output augmented_instructions.jsonl \
    --repeat 2
```

**Key Arguments:**
*   `--dataset_name`: The raw text dataset to augment.
*   `--output`: Output file path.
*   `--repeat`: Number of times to repeat the augmentation process per entry.

### Paraphrasing & Rephrasing

#### `augmentation/augment-paraphrases.py`

Generates paraphrased versions of text using the OpenAI API. It aims to maintain factual details while rephrasing the content.

**Usage:**
```bash
python augmentation/augment-paraphrases.py \
    --dataset_name hugo/knowledge-injection-1 \
    --output paraphrased.jsonl \
    --model gpt-4o \
    --temperature 0.3
```

#### `augmentation/augment-rephrasing.py`

Generates diverse rephrasings of text using the OpenAI API. Unlike simple paraphrasing, this script can apply specific styles:
*   **Easy:** Simple vocabulary for toddlers.
*   **Medium:** High-quality Wikipedia-style English.
*   **Hard:** Terse, abstruse language for erudite scholars.
*   **QA:** Conversational Question-Answer format.

**Usage:**
```bash
python augmentation/augment-rephrasing.py \
    --dataset_name hugo/knowledge-injection-1 \
    --output rephrased.jsonl \
    --prompts 4 \  # Use all 4 styles
    --model gpt-4o
```

**Key Arguments:**
*   `--prompts`: Number of prompt styles to use (1=QA only, 3=Easy/Med/Hard, 4=All).

<details>
<summary>🔑 <strong>API Key Configuration</strong></summary>

Both OpenAI augmentation scripts check for API keys in the following order:
1.  Command-line arguments (`--api_key`, `--base_url`).
2.  Environment variables (`OPENAI_API_KEY`, `OPENAI_BASE_URL`).

If you are using a custom OpenAI-compatible endpoint (like Azure or a local vLLM server), set the `--base_url` or the `OPENAI_BASE_URL` environment variable.
</details>

### Augmentation Utilities

#### `augmentation/utils/read_compre.py` & `read_compre_pt.py`

These modules provide the logic for the `augment-instructions.py` script.

*   **`read_compre.py`**: Handles the core logic of formatting raw text into the `<CON>...<QUE>...<ANS>` structure required by the Instruction Synthesizer. It manages the iterative process of appending previous context to generate multi-turn comprehension data.
*   **`read_compre_pt.py`**: Contains the massive collection of few-shot templates (`FewShotPattern`) and formatting rules. It defines how to present Reading Comprehension tasks in various styles (e.g., Classic QA, Dialog, Numbered Questions, with/without Chain-of-Thought) to ensure diversity in the synthetic pre-training data.

---

## Custom Evaluation Tasks (RAG)

This project includes custom task definitions for the `lm-evaluation-harness` to evaluate models on standard benchmarks with Retrieval-Augmented Generation (RAG).

### Task Utilities

#### `custom_tasks/utils.py`

This file implements the retrieval logic for the custom tasks. It uses `bm25s` and `Stemmer` to build a BM25 index from a corpus (`hugo/news-corpus-1`).

**Key Functions:**
*   `search(query, chunks)`: Retrieves documents or chunks based on BM25 similarity.
*   `doc_to_text_*`: Partial functions (e.g., `doc_to_text_boolq_top5`) that format the input question by prepending the retrieved context.

> ⚠️ **Corpus Filtering:** The BM25 index creation explicitly filters the source corpus for `example['year'] in ['2023', '2024']`. If you are adapting this to a different corpus, you must either ensure your dataset has these year values or modify the filtering logic in this file.

### Task Configurations

The following YAML files define the evaluation tasks. They follow the naming convention `{task_name}_ragtop{1|5}.yaml`.

*   **RAG Top 1 (`ragtop1`):** Retrieves 1 full document from the corpus.
*   **RAG Top 5 (`ragtop5`):** Retrieves 5 smaller chunks from the corpus.

**Available Tasks:**
| File | Task Name | Dataset | RAG Strategy |
| :--- | :--- | :--- | :--- |
| `arc_challenge_ragtop1.yaml` | `arc_challenge_ragtop1` | `allenai/ai2_arc` (ARC-Challenge) | Top 1 Doc |
| `arc_challenge_ragtop5.yaml` | `arc_challenge_ragtop5` | `allenai/ai2_arc` (ARC-Challenge) | Top 5 Chunks |
| `arc_easy_ragtop1.yaml` | `arc_easy_ragtop1` | `allenai/ai2_arc` (ARC-Easy) | Top 1 Doc |
| `arc_easy_ragtop5.yaml` | `arc_easy_ragtop5` | `allenai/ai2_arc` (ARC-Easy) | Top 5 Chunks |
| `boolq_ragtop1.yaml` | `boolq_ragtop1` | `super_glue` (boolq) | Top 1 Doc |
| `boolq_ragtop5.yaml` | `boolq_ragtop5` | `super_glue` (boolq) | Top 5 Chunks |
| `hellaswag_ragtop1.yaml` | `hellaswag_ragtop1` | `hellaswag` | Top 1 Doc |
| `hellaswag_ragtop5.yaml` | `hellaswag_ragtop5` | `hellaswag` | Top 5 Chunks |
| `openbookqa_ragtop1.yaml` | `openbookqa_ragtop1` | `openbookqa` | Top 1 Doc |
| `openbookqa_ragtop5.yaml` | `openbookqa_ragtop5` | `openbookqa` | Top 5 Chunks |
| `piqa_ragtop1.yaml` | `piqa_ragtop1` | `piqa` | Top 1 Doc |
| `winogrande_ragtop1.yaml` | `winogrande_ragtop1` | `winogrande` | Top 1 Doc |

**Usage with `lm-eval`:**
To evaluate a model using these custom tasks, you must ensure `utils.py` is in the same directory as the YAML files, and include the task names in your command:

```bash
lm_eval --model hf --model_args pretrained=./my_model --tasks arc_challenge_ragtop1,boolq_ragtop5 --include_path ./custom_tasks
```
