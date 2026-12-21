# Function Overview

[![View Source on AtomGit](https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/website-images/r2.12.0/resource/_static/logo_source_en.svg)](https://atomgit.com/mindspore/docs/blob/r2.12.0/docs/mindformers/docs/source_en/feature/overview.md)

MindSpore Transformers dynamic graph (PyNative) provides various functions for the entire process of **pre-training/fine-tuning/inference**, facilitating configuration-based development and optimization. This section summarizes the functions by **general functions**, **training functions**, and **inference functions**.

## General Functions

| Function    | Description                             |
|--------|---------------------------------|
| Task startup  | One-click startup of single-device, single-node multi-device, and multi-node tasks based on `msrun`.  |
| Configuration file description| YAML in dataclass style, which centrally manages all configurable items for training.|
| Logs    | Log structure and storage description.                     |

## Training Functions

| Function               | Description                                                                          |
|-------------------|------------------------------------------------------------------------------|
| Dataset              | Megatron dataset (`BlendedMegatronDatasetDataLoader`) with preprocessed `.bin`/`.idx`, supporting multi-source mixing.|
| Hyperparameters and optimizers for training        | AdamW/Muon optimizers and learning rate strategy with warmup.                                           |
| Distributed parallel training          | DP/FSDP, TP, PP, CP, EP, and SP multi-dimensional hybrid parallelism.                                              |
| Training memory optimization           | Recomputation (full/select), fine-grained SWAP, and CPU offload.                                      |
| Safetensors weights   | Safetensors sharded saving and loading, supporting asynchronous saving and redundancy elimination.                                            |
| Resumable training             | Step-level resumable training, reducing the cost caused by interruptions in large-scale training.                                                     |
| Training metric monitoring and profiling| grad/param norms, loss monitoring, and MaxLogits numerical health monitoring and performance analysis.                                |
| Other training features           | Gradient accumulation, gradient clipping, and operator fusion.                                                            |

## Inference Functions

| Function   | Description                                                                 |
|------|--------------------------------------------------------------------|
| Forward inference | Batched greedy text generation driven by `run_mode: predict`, reusing the training YAML and parallel sharding path, with support for HuggingFace and MindFormers weights. |
