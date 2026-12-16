# 推理

[![查看源文件](https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/website-images/r2.12.0/resource/_static/logo_source.svg)](https://atomgit.com/mindspore/docs/blob/r2.12.0/docs/mindformers/docs/source_zh_cn/feature/inference.md)

MindSpore Transformers 动态图（PyNative）支持基于训练或微调得到的权重直接进行**前向推理**（批量贪心解码），复用训练的 YAML 配置与并行策略，无需权重转换或图编译。

推理任务需要完成以下三步：

- 在训练 YAML 基础上把顶层 `run_mode` 设置为 `predict`，并补充 `inference` 段；
- 通过 `checkpoint.load_path` 指定权重目录，tokenizer 从同一目录加载；
- 使用 `run_mindformer.py` 拉起任务，由 rank 0 将生成结果写入 `inference.output` 指定的文件。

> **注意**
>
> 推理为纯文本补全，prompt 不会套用 chat template（需在数据预处理阶段套用），解码为贪心策略，不支持采样、beam search。`run_mode` 缺省为 `train`，须显式设为 `predict`。

## 一、配置推理任务

### 1.1 开启推理流程

在可直接训练的 YAML 基础上修改或新增以下字段：

```yaml
run_mode: 'predict'                                   # 顶层字段，predict 进入推理流程
checkpoint:
  load_path: "/path/to/weights_with_tokenizer"        # 权重与 tokenizer 的统一入口
inference:
  input_data: "/path/to/prompts.jsonl"                # prompt 或 prompt 文件
  max_new_tokens: 128                                 # 每个样本最多生成的 token 数
  batch_size: 8                                       # 每次前向的样本数
  output: "./output/inference_result.jsonl"           # 结果落盘路径，格式由扩展名决定
```

`run_mode: predict` 时，`train_dataset`、`optimizer`、`lr_scheduler`、`callbacks`、`monitor` 等训练侧配置可删除，保留也不生效；缺少 `inference` 段会在初始化阶段直接报错。

`inference` 段支持以下字段：

| 字段 | 默认值 | 说明 |
|---|---|---|
| `input_data` | 无 | 推理输入，支持字面 prompt、文件路径、单条 dict 或列表，详见[准备推理输入](#二准备推理输入)。 |
| `max_new_tokens` | `50` | 每个样本最多新生成的 token 数，须为正整数。 |
| `batch_size` | `8` | 每次前向解码的样本数，须为正整数。 |
| `output` | `inference_result.jsonl` | 结果保存路径，支持 `.jsonl`、`.json`、`.txt` 或无扩展名。 |

### 1.2 配置权重与 tokenizer

推理的权重与 tokenizer 共用 `checkpoint.load_path` 一个入口，该路径必须是能识别出权重文件的有效目录，格式由程序自动识别：

- HuggingFace safetensors 权重目录：目录中存在 `model.safetensors` 或 `*model.safetensors.index.json`；
- MindFormers 权重：训练保存根目录或其下的 `iteration_*` 目录，仅加载模型权重，不读取优化器状态；
- 仅包含 LoRA 适配器的目录：需额外通过 `checkpoint.base_load_path` 指定基座权重。

tokenizer 从同一目录加载，目录中至少包含 `tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`、`tokenizer.model`、`spiece.model` 中的一个文件。HuggingFace 权重通常自带 tokenizer；MindFormers checkpoint 只保存权重，需要把 tokenizer 文件手动拷贝到该目录，否则报错提示缺少 tokenizer 文件。

tokenizer 的 `pad_token_id` 用于输入右填充与无效样本占位；未定义时回退使用 `eos_token_id`，两者都不存在时报错。

推理会自动剥离训练专用的 MTP 层，无需手动修改模型配置。

## 二、准备推理输入

`inference.input_data` 支持以下形式：

| 形式 | 说明 |
|---|---|
| `str`（已存在的文件路径） | `.jsonl` 文件按行解析 JSON 对象；其他后缀或无后缀的文件按纯文本处理，每个非空行作为一条 prompt |
| `str`（其他） | 作为单条字面 prompt |
| `dict` | 单条记录 |
| `list[dict]` | 多条记录 |
| `list[str]` | 多条字面 prompt |

每条记录使用 `instruction` 字段作为 prompt 文本；`instruction` 非空时，可选的 `input` 字段以换行拼接在其后，`instruction` 为空时直接使用 `input`。`.jsonl` 文件示例：

```jsonl
{"instruction": "用一句话介绍量子计算"}
{"instruction": "把下面的句子翻译成英文", "input": "今天天气很好"}
```

纯文本文件示例：

```text
用一句话介绍量子计算
请写出快速排序的实现思路
```

字段名可通过 `Trainer.inference(dataset_field=...)` 修改，默认 `instruction`。无效样本（`instruction` 与 `input` 均为空、编码结果为空，或右填充后长度超过 `model.seq_length`）会记为一条 `error` 记录并跳过，不影响同批其他样本。

## 三、启动推理任务

在 MindSpore Transformers 仓库根目录执行：

```bash
# 单卡
python run_mindformer.py --config /path/to/predict.yaml

# 单机 8 卡
bash scripts/msrun_launcher.sh \
  "run_mindformer.py --config /path/to/predict.yaml" 8
```

多机启动方式参见[启动任务](./start_task.md)。启动日志出现 `Running MindFormers in PYNATIVE_MODE.` 表示已进入动态图流程。

## 四、查看推理结果

结果文件由 rank 0 写入，输出格式由 `inference.output` 的扩展名决定：

| 扩展名 | 输出内容 |
|---|---|
| `.jsonl` | 每个样本一行，按输入顺序写入 |
| `.json` | 所有样本组成一个 JSON 数组 |
| `.txt` 或无扩展名 | 每行一个生成文本 |
| 其他 | 配置校验阶段报错 |

`.jsonl` 与 `.json` 中每个样本包含以下字段：

| 字段 | 说明 |
|---|---|
| `sample_idx` | 样本在输入中的序号，从 0 开始 |
| `generated_ids` | prompt token 与新生成 token 拼接后的完整 id 序列 |
| `generated_text` | 仅新生成部分的解码文本，保留特殊 token |
| `instruction` / `input` | 原始输入回显，便于与输入对齐 |
| `error` | 仅失败样本包含，内容为错误信息 |

`.jsonl` 结果示例：

```json
{"sample_idx": 0, "generated_ids": [11, 22, 33, 44], "generated_text": " 量子计算利用量子比特…", "instruction": "用一句话介绍量子计算"}
```

tokenize 阶段失败的样本会记录为一条错误记录后跳过（`.txt` 或无后缀时该行是完整的结果 JSON）；前向计算中出现异常则直接终止任务。

## 五、并行与性能说明

`parallelism` 段可直接沿用训练配置，并行维度的约束（如各维度乘积等于进程数）与训练一致，详见[分布式并行训练](./parallel_training.md)。

PP 推理要求 `pipeline_parallel_interleave_num=1`、`pipeline_parallel_overlap_b_f=False`、`swap.enable=False`，否则启动时直接报错。

增大 `batch_size` 可提升吞吐，但受显存与 `model.seq_length` 限制。

## 六、自定义脚本调用

推理接口为 `Trainer.inference()`，可在脚本中直接调用：

```python
from mindformers.trainer import Trainer

trainer = Trainer(config="/path/to/predict.yaml")

results = trainer.inference(
    input_data=["用一句话介绍量子计算", "hello"],  # 覆盖 inference.input_data
    max_new_tokens=64,                            # 覆盖 inference.max_new_tokens
    batch_size=4,                                 # 覆盖 inference.batch_size
    output="./output/result.jsonl",               # 覆盖 inference.output
    dataset_field="instruction",                  # jsonl 记录中的 prompt 字段名
)

# results 为 [(sample_idx, generated_ids), ...]
```

`Trainer.inference()` 要求配置中 `run_mode` 为 `predict`，未显式传入的参数取 `inference` 段的配置值。

## 七、约束与注意事项

- `max_new_tokens` 与 prompt token 数之和受 `model.seq_length` 约束，达到上限的样本会提前停止生成；
- `batch_size`、`max_new_tokens` 在所有 rank 上必须保持一致，否则批次边界会错位；
- 每次运行都会覆盖 `inference.output` 指向的已有文件，不提供断点续推。

## 相关文档

- 任务拉起方式与多机参数：[启动任务](./start_task.md)
- 配置字段总览与 `inference` 段位置：[配置文件说明](./configuration.md)
- 并行维度与 world_size 约束：[分布式并行训练](./parallel_training.md)
- 权重目录格式与保存结构：[权重保存与加载](./save_load_checkpoint.md)
- 推理所用的微调产物：[全参微调与 LoRA 微调](./finetune.md)
