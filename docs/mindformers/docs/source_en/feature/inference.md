# Inference

[![View Source on AtomGit](https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/website-images/r2.12.0/resource/_static/logo_source_en.svg)](https://atomgit.com/mindspore/docs/blob/r2.12.0/docs/mindformers/docs/source_en/feature/inference.md)

MindSpore Transformers dynamic graph (PyNative) supports **forward inference** directly on weights obtained from training or fine-tuning (batched greedy decoding), reusing the training YAML configuration and parallel strategies, with no weight conversion or graph compilation.

An inference task consists of the following steps:

- Set the top-level `run_mode` to `predict` in the training YAML and add an `inference` section.
- Set `checkpoint.load_path` to the weights directory; the tokenizer is loaded from the same directory.
- Launch the task with `run_mindformer.py`; rank 0 writes the generated results to the file specified by `inference.output`.

> **Note**
>
> Inference is plain text completion: prompts are not rendered with a chat template (apply templates during data preprocessing), decoding is greedy, and sampling and beam search are not supported. `run_mode` defaults to `train` and must be set to `predict`.

## 1. Configuring an Inference Task

### 1.1 Enabling the Inference Flow

Modify or add the following fields in a YAML that can be used for training directly:

```yaml
run_mode: 'predict'                                   # Top-level field; predict enters the inference flow
checkpoint:
  load_path: "/path/to/weights_with_tokenizer"        # Single entry for weights and tokenizer
inference:
  input_data: "/path/to/prompts.jsonl"                # Prompt or prompt file
  max_new_tokens: 128                                 # Maximum number of tokens generated per sample
  batch_size: 8                                       # Number of samples per forward pass
  output: "./output/inference_result.jsonl"           # Result path; the format is determined by the extension
```

With `run_mode: predict`, training-side sections such as `train_dataset`, `optimizer`, `lr_scheduler`, `callbacks`, and `monitor` can be removed; if retained, they have no effect. If the `inference` section is missing, the task fails immediately during initialization.

The `inference` section supports the following fields:

| Field | Default | Description |
|---|---|---|
| `input_data` | None | Inference input. Supports a literal prompt, a file path, a single dict, or a list. For details, see [Preparing Inference Input](#2-preparing-inference-input). |
| `max_new_tokens` | `50` | Maximum number of new tokens generated per sample. Must be a positive integer. |
| `batch_size` | `8` | Number of samples decoded per forward pass. Must be a positive integer. |
| `output` | `inference_result.jsonl` | Result path. Supports `.jsonl`, `.json`, `.txt`, or no extension. |

### 1.2 Configuring Weights and Tokenizer

Inference uses the single `checkpoint.load_path` entry for both weights and tokenizer. The path must be a valid directory in which weights can be recognized, and the format is detected automatically:

- HuggingFace safetensors weights: the directory contains `model.safetensors` or `*model.safetensors.index.json`.
- MindFormers weights: the training save root directory or an `iteration_*` directory under it. Only model weights are loaded; optimizer states are not read.
- Adapter-only directories: `checkpoint.base_load_path` must additionally point to the base weights.

The tokenizer is loaded from the same directory, which must contain at least one of `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `tokenizer.model`, or `spiece.model`. HuggingFace weights usually include the tokenizer. MindFormers checkpoints store weights only, so copy the tokenizer files into that directory manually; otherwise an error indicating missing tokenizer files is reported.

The tokenizer's `pad_token_id` is used for right padding and for holding invalid samples. If it is not defined, `eos_token_id` is used instead; if neither exists, an error is reported.

Inference automatically removes the training-only MTP layers; no manual model configuration change is required.

## 2. Preparing Inference Input

`inference.input_data` supports the following forms:

| Form | Description |
|---|---|
| `str` (an existing file path) | A `.jsonl` file is parsed line by line as JSON objects. Files with any other suffix, or with no suffix, are treated as plain text and each non-empty line is used as one prompt. |
| `str` (other) | Used as a single literal prompt. |
| `dict` | A single record. |
| `list[dict]` | Multiple records. |
| `list[str]` | Multiple literal prompts. |

Each record uses the `instruction` field as the prompt text; when `instruction` is non-empty, the optional `input` field is appended after a newline, and when `instruction` is empty, `input` is used alone. Example `.jsonl` file:

```jsonl
{"instruction": "Describe quantum computing in one sentence"}
{"instruction": "Translate the following sentence into English", "input": "今天天气很好"}
```

Example plain text file:

```text
Describe quantum computing in one sentence
Explain the idea of quicksort
```

The field name can be changed through `Trainer.inference(dataset_field=...)` and defaults to `instruction`. An invalid sample (both `instruction` and `input` empty, an empty tokenization result, or a right-padded length exceeding `model.seq_length`) is recorded as an `error` entry and skipped, without affecting other samples in the same batch.

## 3. Starting an Inference Task

Run from the root of the MindSpore Transformers repository:

```bash
# Single card
python run_mindformer.py --config /path/to/predict.yaml

# Single machine, 8 cards
bash scripts/msrun_launcher.sh \
  "run_mindformer.py --config /path/to/predict.yaml" 8
```

For multi-node launch, see [Starting Tasks](./start_task.md). The appearance of `Running MindFormers in PYNATIVE_MODE.` in the startup logs indicates that the dynamic graph flow has been entered.

## 4. Viewing Inference Results

The result file is written by rank 0, and its format is determined by the extension of `inference.output`:

| Extension | Output |
|---|---|
| `.jsonl` | One sample per line, written in input order |
| `.json` | All samples in a JSON array |
| `.txt` or no extension | One generated text per line |
| Other | An error is reported during configuration validation |

Each sample in `.jsonl` and `.json` contains the following fields:

| Field | Description |
|---|---|
| `sample_idx` | Sample index in the input, starting from 0 |
| `generated_ids` | Complete id sequence of prompt tokens followed by newly generated tokens |
| `generated_text` | Decoded text of the newly generated part only, with special tokens kept |
| `instruction` / `input` | Original input echoed for alignment |
| `error` | Present only for failed samples, containing the error message |

Example `.jsonl` result:

```json
{"sample_idx": 0, "generated_ids": [11, 22, 33, 44], "generated_text": " Quantum computing uses qubits...", "instruction": "Describe quantum computing in one sentence"}
```

Samples that fail at the tokenization stage are recorded as an error entry and skipped (with `.txt` or no extension, that line is the full result JSON); an exception during the forward pass terminates the task.

## 5. Parallelism and Performance

The `parallelism` section can be inherited from the training configuration, and the constraints on parallel dimensions (for example, the product of all dimensions must equal the number of processes) are the same as in training. For details, see [Distributed Parallel Training](./parallel_training.md).

PP inference requires `pipeline_parallel_interleave_num=1`, `pipeline_parallel_overlap_b_f=False`, and `swap.enable=False`; otherwise the task fails at startup.

A larger `batch_size` improves throughput but is limited by memory and `model.seq_length`.

## 6. Calling from a Custom Script

The inference interface is `Trainer.inference()`, which can be called directly from a script:

```python
from mindformers.trainer import Trainer

trainer = Trainer(config="/path/to/predict.yaml")

results = trainer.inference(
    input_data=["Describe quantum computing in one sentence", "hello"],  # Overrides inference.input_data
    max_new_tokens=64,                            # Overrides inference.max_new_tokens
    batch_size=4,                                 # Overrides inference.batch_size
    output="./output/result.jsonl",               # Overrides inference.output
    dataset_field="instruction",                  # Prompt field name in jsonl records
)

# results is [(sample_idx, generated_ids), ...]
```

`Trainer.inference()` requires `run_mode` to be `predict` in the configuration; arguments not passed explicitly take the values from the `inference` section.

## 7. Constraints and Notes

- The sum of `max_new_tokens` and the prompt token count is bounded by `model.seq_length`; samples that reach the limit stop generating early.
- `batch_size` and `max_new_tokens` must be identical on all ranks, otherwise batch boundaries drift apart.
- Each run overwrites the existing file at `inference.output`; there is no resume support.

## Related Documents

- Task launch methods and multi-node parameters: [Starting Tasks](./start_task.md)
- Configuration field overview and the `inference` section: [Configuration File Description](./configuration.md)
- Parallel dimensions and world_size constraints: [Distributed Parallel Training](./parallel_training.md)
- Weight directory format and saving layout: [Weight Saving and Loading](./save_load_checkpoint.md)
- Fine-tuning outputs used for inference: [Full-Parameter Fine-Tuning and LoRA Fine-Tuning](./finetune.md)
