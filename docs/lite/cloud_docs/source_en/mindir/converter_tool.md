# Offline Conversion of Inference Models

[![View Source on AtomGit](https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/website-images/r2.12.0/resource/_static/logo_source_en.svg)](https://atomgit.com/mindspore/docs/blob/r2.12.0/docs/lite/cloud_docs/source_en/mindir/converter_tool.md)

## Overview

MindSpore Lite cloud-side inference provides tools for offline conversion of models, supports many types of model conversions, and the converted models can be used for inference. Command line parameters include a variety of personalized options to provide users with convenient conversion paths.

The currently supported input formats are MindSpore, TensorFlow Lite, Caffe, TensorFlow, and ONNX.

The `mindir` model converted by the converter supports the converter companion and higher versions of the Runtime inference framework to perform inference.

Note: Due to interface compatibility issues, the conversion tool cannot be run in CANN packages below version 7.5. The version number of the CANN package is the content in the latest/version.cfg directory of the CANN package installation directory.

## Linux Environment Usage Instructions

### Environment Preparation

To use MindSpore Lite cloud-side inference model converter, the following environment preparation is required.

- [Compile](https://www.mindspore.cn/lite/cloud_docs/en/r2.12.0/use/build.html) or [download](https://www.mindspore.cn/lite/docs/en/r2.12.0/use/downloads.html) model converter.
- Add the dynamic link libraries required by the converter to the environment variable LD_LIBRARY_PATH.

    ```bash
    export LD_LIBRARY_PATH=${PACKAGE_ROOT_PATH}/tools/converter/lib:${LD_LIBRARY_PATH}
    ```

    ${PACKAGE_ROOT_PATH} is the path of the compiled or downloaded package after unpacking.

### Directory Structure

```text
mindspore-lite-{version}-linux-x64
└── tools
    └── converter
        ├── include                            # Custom operators, model parsing, node parsing, conversion optimization registration headers
        ├── converter                          # Model converter
        │   └── converter_lite                 # Executable programs
        └── lib                                # Dynamic libraries that the converter depends on
            ├── libmindspore_glog.so.0         # Glog dynamic libraries
            ├── libascend_pass_plugin.so       # Register for Ascend Backend Graph Optimization Plugin Dynamic Library
            ├── libmindspore_core_lite.so      # MindSpore Core dynamic library
            ├── libmindspore_graph_ir_lite.so  # GE IR integration dynamic library
            ├── libmindspore_ops_lite.so       # Operator dynamic library
            ├── libmindspore_converter.so      # Dynamic library for model conversion
            ├── libmslite_converter_plugin.so  # Model conversion plugin
            ├── libopencv_core.so.4.5          # Dynamic libraries for OpenCV
            ├── libopencv_imgcodecs.so.4.5     # Dynamic libraries for OpenCV
            └── libopencv_imgproc.so.4.5       # Dynamic libraries for OpenCV
        ├── third_party                        # Third party model proto definition
```

### Description of Parameters

MindSpore Lite cloud-side inference model converter provides various parameter settings that users can choose to use according to their needs. In addition, users can enter `./converter_lite --help` for live help.

Detailed parameter descriptions are provided below.

| Parameters  |  Required or not   |  Description of parameters  | Value range | Default values | Remarks |
| -------- | ------- | ----- | --- | ---- | ---- |
| `--help` | Not | Print all help information. | - | - | - |
| `--fmk=<FMK>` | Required | The original format of the input model. | MINDIR, CAFFE, TFLITE, TF, ONNX | - | - |
| `--modelFile=<MODELFILE>` | Required | The path of the input model. When `--fmk=ONNX`, it can also be a directory. For details, see the notes. | - | - | - |
| `--outputFile=<OUTPUTFILE>` | Required | The path to the output model, without the suffix, can be automatically generated with the `.mindir` suffix. When `--modelFile` is a directory, this parameter indicates the output root directory. For details, see the notes. | - | - | - |
| `--weightFile=<WEIGHTFILE>` | Required when converting Caffe models | The path to the input model weight file. | - | - | - |
| `--configFile=<CONFIGFILE>` | Not | 1. can be used as a post-training quantization profile path; 2. can be used as an extended function profile path.  | - | - | - |
| `--inputShape=<INPUTSHAPE>` | Not | Set the dimensions of the model inputs, and keep the order of the input dimensions the same as the original model. The model structure can be further optimized for some specific models, but the converted model will probably lose the dynamic shape properties. Multiple inputs are split by `;`, along with double quotes `""`. | e.g.  "inTensorName_1: 1,32,32,4;inTensorName_2:1,64,64,4;" | - | - |
| `--saveType=<SAVETYPE>` | Not | Set the exported model as `mindir` model or `ms` model. | MINDIR, MINDIR_LITE | MINDIR | Only models converted with saveType set to MINDIR can be used for inference on the cloud-side version. |
| `--optimize=<OPTIMIZE>` | Not | Set the optimization accomplished in the process of converting model. | none, general, ascend_oriented| general | - |
| `--infer=<INFER>` | Not | Set whether to perform pre-inference when the conversion is completed. | true, false | false | - |
| `--inputDataFormat=<INPUTDATAFORMAT>` | Not | Set the input format of the exported model, valid only for 4-dimensional inputs. | NHWC, NCHW | - | - |
| `--fp16=<FP16>` | Not | Set whether the weights in float32 data format need to be stored in float16 data format during model serialization. | on, off | off | Not supported at the moment|
| `--inputDataType=<INPUTDATATYPE>` | Not | Set the data type of the quantized model input tensor. Only if the quantization parameters (scale and zero point) of the model input tensor are available. The default is to keep the same data type as the original model input tensor. | FLOAT32, INT8, UINT8, DEFAULT | DEFAULT | Not supported at the moment |
| `--outputDataType=<OUTPUTDATATYPE>` | Not | Set the data type of the quantized model output tensor. Only if the quantization parameters (scale and zero point) of the model output tensor are available. The default is to keep the same data type as the original model output tensor. | FLOAT32, INT8, UINT8, DEFAULT | DEFAULT | Not supported at the moment |
| `--device=<DEVICE>` | Not | Set target device when converting model. The use case is when on the Ascend device, if you need to the converted model to have the ability to use Ascend backend to perform inference, you can set the parameter. If it is not set, the converted model will use CPU backend to perform inference by default. |  Ascend, Ascend310, Ascend310P | - |This option will be deprecated. It is replaced by setting `optimize` option to `ascend_oriented` |
| `--optimizeTransformer=<OPTIMIZETRANSFORMER>` | Not | Set whether to do transformer-fusion or not. | true, false | false | - |

Notes:

- The parameter name and the parameter value are connected by an equal sign without any space between them.
- Caffe models are generally divided into two files: `*.prototxt` model structure, corresponding to the `--modelFile` parameter, and `*.caffemodel` model weights, corresponding to the `--weightFile` parameter.
- The `configFile` configuration file uses the `key=value` approach to define the relevant parameters.
- `--optimize` parameter is used to set the mode of optimization during the offline conversion. If this parameter is set to none, no relevant graph optimization operations will be performed during the offline conversion phase of the model, and the relevant graph optimization operations will be done during the execution of the inference phase. The advantage of this parameter is that the converted model can be deployed directly to any CPU/Ascend hardware backend since it is not optimized in a specific way, while the disadvantage is that the initialization time of the model increases during inference execution. If this parameter is set to general, general optimization will be performed, such as constant folding and operator fusion (the converted model only supports CPU hardware backend, not Ascend backend). If this parameter is set to ascend_oriented, the optimization for Ascend hardware will be performed (the converted model only supports Ascend hardware backend).
- For the MindSpore model, since it is already a `mindir` model, two approaches are suggested:

    Inference is performed directly without offline conversion.

    When using offline conversion, setting `--optimize` to general in CPU hardware backend (for general optimization), setting `--optimize` to ascend_oriented in Ascend hardware. The relevant optimization is done in the offline phase to reduce the initialization time of inference execution.

- When `--modelFile` is a directory, batch conversion is performed: the directory must contain subdirectories named `rank0`, `rank1`, ..., `rankn` consecutively starting from `rank0`. The converter recursively converts every `*.onnx` file under each `rankN` directory, generates one same-named `*.mindir` for each `*.onnx`, and all models of the batch share one deduplicated external weight file. Directories and `*.onnx` files outside the `rankN` directories are ignored.
    - Currently only ONNX to MINDIR conversion is supported, and `--optimize=none` must be set. `--inputShape` and `--configFile` are not supported.
    - `--outputFile` must be the output root directory (without a trailing `/`). The output layout mirrors the input rank directories: a model at `<modelFile>/rankN/<subdir>/x.onnx` is converted to `<outputFile>/rankN/<subdir>/x.mindir`, and the shared external weight file is `<outputFile>/variables/data_0`.
    - The relative path of the weight root is recorded in each converted `mindir`. When deploying, keep the relative position between the `mindir` and `variables/data_0` unchanged, otherwise loading the model fails because the weight file cannot be found.

### Usage Examples

The following selects common examples to illustrate the use of the conversion command.

- Take the Caffe model LeNet as an example and execute the conversion command.

    ```bash
    ./converter_lite --fmk=CAFFE --saveType=MINDIR --optimize=none --modelFile=lenet.prototxt --weightFile=lenet.caffemodel --outputFile=lenet
    ```

    In this example, because the Caffe model is used, two input files, model structure and model weights, are required. Together with the other two required parameters, fmk type and output path, it can be executed successfully.

    The result is shown as:

    ```text
    CONVERT RESULT SUCCESS:0
    ```

    This indicates that the Caffe model has been successfully converted into a MindSpore Lite cloud-side inference model, obtaining the new file `lenet.mindir`.

- Take MindSpore, TensorFlow Lite, TensorFlow and ONNX models as examples and execute the conversion command.

    - MindSpore model `model.mindir`

    ```bash
    ./converter_lite --fmk=MINDIR --saveType=MINDIR --optimize=general --modelFile=model.mindir --outputFile=model
    ```

    - TensorFlow Lite model `model.tflite`

    ```bash
    ./converter_lite --fmk=TFLITE --saveType=MINDIR --optimize=none --modelFile=model.tflite --outputFile=model
    ```

    - TensorFlow model `model.pb`

    ```bash
    ./converter_lite --fmk=TF --saveType=MINDIR --optimize=none --modelFile=model.pb --outputFile=model
    ```

    - ONNX model `model.onnx`

    ```bash
    ./converter_lite --fmk=ONNX --saveType=MINDIR --optimize=none --modelFile=model.onnx --outputFile=model
    ```

    In all of the above cases, the following conversion success message is displayed and the `model.mindir` target file is obtained at the same time.

    ```text
    CONVERT RESULT SUCCESS:0
    ```

- Take an ONNX model directory as an example to convert all models under the directory in a batch with shared weights.

    ```bash
    ./converter_lite --fmk=ONNX --saveType=MINDIR --optimize=none --modelFile=./models --outputFile=./out
    ```

    Suppose the `./models` directory is structured as follows:

    ```text
    models
    ├── rank0
    │   ├── prefill
    │   │   └── qwen3_llm_prefill.onnx
    │   └── decode
    │       └── qwen3_llm_decode.onnx
    └── rank1
        ├── prefill
        │   └── qwen3_llm_prefill.onnx
        └── decode
            └── qwen3_llm_decode.onnx
    ```

    After a successful conversion, the `./out` directory is structured as follows, where `variables/data_0` is the external weight file shared by all models:

    ```text
    out
    ├── rank0
    │   ├── prefill
    │   │   └── qwen3_llm_prefill.mindir
    │   └── decode
    │       └── qwen3_llm_decode.mindir
    ├── rank1
    │   ├── prefill
    │   │   └── qwen3_llm_prefill.mindir
    │   └── decode
    │       └── qwen3_llm_decode.mindir
    └── variables
        └── data_0
    ```
