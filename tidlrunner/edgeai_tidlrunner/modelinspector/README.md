# 🔍 Edge AI Model Inspector

An interactive HTML visualization tool for analyzing ONNX models compiled with TIDL. Model Inspector provides comprehensive insights into model structure, performance, accuracy, and hardware acceleration.

---

## 📋 Table of Contents

- [What is Model Inspector?](#what-is-model-inspector)
- [Key Features](#key-features)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [Understanding the Interface](#understanding-the-interface)
- [What Does `inspect` Command Do?](#what-does-inspect-command-do)
- [Output Files and JSON Structure](#output-files-and-json-structure)
- [Requirements](#requirements)

---

## What is Model Inspector?

Model Inspector is a **report generator built into tidlrunner**. When a model is compiled, run or evaluated, it collects the results and writes them to one JSON file and one interactive HTML report. It shows:

1. ✅ **Layer mapping** - which ONNX nodes run on TIDL, TVM or ARM, and why a node was not accelerated
2. ✅ **Performance** - timing, cycles and memory per layer
3. ✅ **Accuracy** - layer-by-layer activation comparison against a reference, with SNR metrics (from the `inspect` command)
4. ✅ **Interactive HTML** with visualizations

**Input:** a model compiled with tidlrunner (plus a dataset for the accuracy analysis)
**Output:** `modelinspector.json` and a self-contained `modelinspector.html` you can open in any browser

---

## Key Features

##### 📊 Comprehensive Analysis

| Feature | What You Get |
|---------|-------------|
| **Interactive ONNX Model Graph** | Node-based visualization with zoom, pan, search |
| **TIDL Subgraph Visualization** | See which layers run on C7x DSP |
| **Performance Profiling** | Per-layer timing, memory usage, cycle counts |
| **Accuracy Analysis** | Layer-by-layer activation comparison (TIDL vs reference) |
| **SNR Metrics** | Signal-to-noise ratio for each layer |
| **Tree View** | Hierarchical model structure navigation |

##### 🎨 User-Friendly Interface

- **Tabbed Navigation** - Switch between Model Graph, TIDL Subgraphs and Performance
- **Click-to-Explore** - Click any layer to see detailed information
- **Search & Filter** - Find layers quickly by name or type
- **Export-Ready** - Share HTML files with your team (no server needed!)

##### 🚀 Automated Workflow

Model Inspector is part of the normal tidlrunner commands, so there is no separate tool to run. `compile`, `infer` and `evaluate` generate or update the report automatically (see [Other Commands Also Update the Report](#other-commands-also-update-the-report)).

The `inspect` command is the full version: one command runs compile and infer plus the reference passes, so you also get the layer-by-layer accuracy analysis without running those steps separately.

---

## Quick Start

##### Basic Usage

The report is generated as part of the regular commands. Compiling a model is enough to get one with the layer mapping, performance and memory:

```bash
tidlrunner-cli compile \
  --config_path data/configs/samples/models/vision/classification/imagenet1k/torchvision/mobilenet_v2_tv_config.yaml \
  --target_device AM62A
```

##### Full Analysis with `inspect`

To also get the accuracy analysis, use the `inspect` command:

```bash
tidlrunner-cli inspect \
  --config_path data/configs/samples/models/vision/classification/imagenet1k/torchvision/mobilenet_v2_tv_config.yaml \
  --target_device AM62A
```

This single command will:
1. Compile your model for TIDL
2. Run inference on your dataset
3. Compare TIDL vs ONNX reference outputs
4. Generate interactive HTML report

Pass `--no_inspector` to any command to skip the report.

##### Output Location

The report is generated next to the compiled model:
```
work_dirs/compile/AM62A/8bits/{model_id}/inspect/modelinspector.html
work_dirs/compile/AM62A/8bits/{model_id}/inspect/modelinspector.json
```
If `modelinspector.json` already exists it is reused, so delete it to regenerate the report from scratch.

---

## Usage Examples

##### Example 1: Image Classification

```bash
tidlrunner-cli inspect \
  --config_path data/configs/samples/models/vision/classification/imagenet1k/torchvision/mobilenet_v2_tv_config.yaml \
  --target_device AM62A
```

##### Example 2: Object Detection

```bash
tidlrunner-cli inspect \
  --config_path data/configs/samples/models/vision/detection/coco/edgeai-mmdet/yolox_s_lite_640x640_20220221_model_config.yaml \
  --target_device AM62A
```

##### Example 3: With Custom Settings

```bash
tidlrunner-cli inspect \
  --model_path data/configs/samples/models/vision/classification/imagenet1k/torchvision/mobilenet_v2_tv.onnx \
  --data_name image_files_dataloader \
  --data_path data/datasets/imagenetv2c/val \
  --target_device AM62A
```

**Parameters Explained:**
- `--model_path`: Your ONNX model file
- `--data_name`: Dataloader type (see Available Dataloaders below)
- `--data_path`: Path to your dataset

##### Example 4: Skip the Inspector

```bash
tidlrunner-cli compile \
  --config_path data/configs/samples/models/vision/classification/imagenet1k/torchvision/mobilenet_v2_tv_config.yaml \
  --target_device AM62A \
  --no_inspector
```

`--no_inspector` skips generating and updating `modelinspector.json` and `modelinspector.html`, including the updates made after EVM runs. An existing report is left untouched. It works with every command that produces the report (`compile`, `infer`, `evaluate` and `inspect`).

**Use when:** you only care about the compile and infer results and want to save the time the report takes to build.

##### Supported Session Types

| Session type | Description | Devices |
|--------------|-------------|---------|
| `onnxrt` | ONNX Runtime with TIDL | All supported devices |
| `tvmrt` | TVM runtime; layers offloaded to TIDL show their TIDL performance | AM62D only |

The compiled device is recorded in `metadata.target_device`. The AM62D flow uses its own environment; see `docs/setup_am62d.md`.

---

## Understanding the Interface

The Model Inspector HTML has **4 main tabs** for different analysis views: Model Summary, Subgraphs, Performance and Analysis.

##### 1️⃣ **Model Summary Tab**

The tab has a **summary** at the top and a **Model Visualization** graph below it.

###### Summary

![Model Summary](assets/model_summary.png)

1. **Model Info** - model name, task, parameter count, opset and IR version.
2. **Architecture** - a bar showing where the layers run, with a count under it:
   - Green - **NPU with TIDL**: runs on the accelerator through TIDL
   - Blue - **NPU without TIDL**: runs on the accelerator through TVM (`tvmrt` only)
   - Red - **ARM**: not accelerated, runs on the CPU
3. **Input Specification** - name and shape of the model input.
4. **Output Specification** - name and shape of the model output.
5. **Operator Summary** - for each operator type, how many layers run on NPU with TIDL, NPU without TIDL and ARM.

In this example 51 layers run on TIDL and 1 falls back to ARM (the thin red part of the bar).

###### TVM example (`tvmrt`, AM62D)

![Model Summary TVM](assets/model_summary_tvm.png)

1. **NPU with TIDL** - 277 layers run on the accelerator through TIDL.
2. **NPU without TIDL** - 30 layers run on the accelerator through TVM (blue part of the bar).
3. **ARM** - 0, so the whole model runs on the NPU.

###### Model Visualization

![Model Visualization](assets/model_visualization.png)

1. **Graph View / Tree View** - switch between the node graph and a list view.
2. **Runtime dropdowns** - layers grouped by runtime, with a count. Pick one to jump to it in the graph.
3. **Node** - one layer. The clicked node is red.
4. **Edge** - data flow between layers, labelled with the tensor shape.
5. **Controls** - zoom, reset, fit, search and fullscreen.
6. **Node Info** - the layer name, type, subgraph, and where it runs.
7. **Reason** - why the layer did not run on TIDL.
8. **Tensor Shapes** - input and output shapes of the layer.

---

##### 2️⃣ **Subgraphs Tab**

The tab has three views, selected with the buttons at the top left of the graph:

| View | What it shows |
|------|---------------|
| **Overview** (default) | The whole model as a graph of subgraphs and how they are connected |
| **NPU** | The layers inside one selected subgraph |
| **ONNX** | The original ONNX nodes of one selected subgraph |

###### Overview

![Subgraph Overview](assets/subgraph_overview.png)

1. **View buttons** - switch between Overview, NPU and ONNX.
2. **Input** - the model input. Click it to see the input tensor in the panel.
3. **Subgraph** - a group of layers that runs on the accelerator: blue for TIDL, green for TVM (`tvmrt`). Double-click it to open it in the NPU view.
4. **ARM node** - one ONNX node that is not accelerated and runs on the CPU (here a MaxPool). Click it to see the reason.
5. **Arrow** - data flow: the output tensor of one node is the input of the next.
6. **Output** - the model output.
7. **Controls** - zoom in, zoom out, reset, fit all nodes, search and fullscreen.
8. **Layer Details panel** - the details of the clicked node.

In this example one ARM node splits the model into two TIDL subgraphs. An ARM node in the middle adds a transfer between the accelerator and the CPU, so check its reason to see why it was not accelerated.

###### NPU view: the layers of a subgraph

![Subgraph Layer Details](assets/subgraph_layer_details.png)

1. **Subgraph dropdown** - choose which subgraph to show.
2. **Layer node** - one TIDL layer. The clicked layer is red.
3. **Edge** - data flow between layers, labelled with the tensor shape.
4. **Controls** - zoom, reset, fit, search and fullscreen.
5. **Tabs** - *Layer Details* and *Analysis*. Analysis appears only for layers that have a comparison.
6. **Layer Identity** - name, type and layer number. A layer built from ONNX nodes also shows **ONNX Fusion**, for example `Conv_0 + Relu_1`.
7. **Inputs / Outputs** - tensor names and shapes of the layer.
8. **GMACS** - compute cost of the layer, and how many inputs and outputs it has (Connections).
9. **Parameters & Configuration** - layer parameters such as weight bits and kernel type. Scroll down to see all of them.



###### Analysis tab: TIDL against the float model

![Subgraph Analysis](assets/subgraph_analysis.png)

1. **Selected layer** - here a BatchNorm layer of `tidl_0`.
2. **Analysis tab** - compares the output of this layer in TIDL with the ONNX float model. It is shown only for layers that have a comparison.
3. **Activation Histogram** - how many values fall in each range of activation values (log scale).
4. **Histogram legend** - red is the ONNX float model (32 bits), blue is TIDL (8 bits). Bars that overlap mean the two agree.
5. **Activation Scatter Plot** - one point per sampled activation value.
6. **Scatter legend** - the points (with their R² value) and the `y = x` line.
7. **Axes** - x is the ONNX value (32 bits) and y is the TIDL value (8 bits). Points on the `y = x` line mean TIDL matches the float model. Points far from it mean quantization error.

---

##### 3️⃣ **Performance Tab**

The Performance tab has a summary table on top and a **Per-Layer Analysis** section below it. The summary shows **estimated** values after `compile`/`inspect` (PC) and **measured** values after `infer`/`evaluate` on the EVM.

###### A. Summary (PC Simulation)

![Performance Summary](assets/performance_summary.png)

1. **Title** - "Estimated Performance Metrics" on a PC run.
2. **Source badge** - "PC Simulation" means the values are estimated on the host.
3. **Num Subgraphs** - Number of subgraphs in the model.
4. **Component** - A subgraph (`TIDL — tidl_0`) or a single layer that runs on the ARM CPU.
5. **Status** - "Accelerated" (green) runs on the NPU. "Non-Accelerated" (red) runs on the ARM CPU.
6. **Layers** - Number of layers in that component.
7. **GMACs** - Giga multiply-accumulate operations of the subgraph.
8. **ARM layer** - A layer that was not offloaded (here `MaxPool_2`) is listed as its own row, with no GMACs.

---

###### B. Cycles Per Layer

![Cycles Per Layer](assets/performace_cycles.png)

1. **Per-Layer Analysis** - Start of the per-layer section. Everything below follows the selected subgraph.
2. **Subgraph dropdown** - Selects the subgraph for the cycles, memory and metrics charts.
3. **Chart title** - Cycles are rough estimates on a PC run.
4. **Total / IO / Kernel buttons** - Show or hide each bar type.
5. **Legend** - Red = total layer cycles, blue = IO cycles, green = kernel-only cycles.
6. **Bars** - One group per layer. IO much higher than Kernel → memory-bound layer. Kernel much higher than IO → compute-bound layer.
7. **Layer Number** - The TIDL layer number (same numbering as the Subgraphs tab).
8. **Footnote** - Offline simulation estimate. On-device counts may vary.

---

###### C. Memory Usage and Metrics Graph

![Memory Usage and Metrics Graph](assets/performace_memory_metrics.png)

1. **Memory Usage (KB)** - Memory used by each layer of the selected subgraph.
2. **DDR / MSMC buttons** - Show or hide each memory type.
3. **Legend** - Red = DDR (off-chip, slowest, largest), green = MSMC (on-chip, shared by all cores).
4. **DDR bar** - High DDR usage means frequent off-chip access, a possible bottleneck.
5. **MSMC bar** - On-chip usage of the layer.
6. **Metrics Graph** - Quantization quality of each layer against the ONNX (32 bits) reference.
7. **Metric dropdown** - Choose SNR (dB), Mean, Median or Max absolute difference.
8. **Sortable table** - Layer number, TIDL layer type and name. Click a header to sort.
9. **Metric value** - Higher SNR is better. Sort on it to find the layers that lose the most accuracy.

⚠️ **SNR and the other metrics are only filled by the `inspect` command.** They compare the TIDL output with the ONNX (32 bits) output, so they need the extra TIDL and ONNX (32 bits) runs that only `inspect` does. After `compile` or `infer` alone this table is empty. The same comparison appears in the **Analysis** tab of the **Subgraphs** tab.

How memory is counted: each layer's input, output and weight volumes are counted once, at the memory they are written to (the destination memory columns of the TIDL performance CSV). A volume is not counted again for the location it is read from.

---

###### D. After an EVM Run

![EVM Performance](assets/performance_evm.png)

After `infer` or `evaluate` on the device (here a TVM + TIDL model on AM62D), the same tab shows hardware values.

1. **Title** - "Hardware Performance Metrics".
2. **Source badge** - "EVM Measurement" (green) means the values are measured on the device.
3. **Num Subgraphs** - Includes both TVM and TIDL subgraphs.
4. **TVM row** - A subgraph compiled by TVM and run on the ARM CPU (`TVM — tvmgen_default_...`).
5. **TIDL row** - A subgraph run on the NPU (`TIDL — tidl_0`).
6. **Layers** - Number of layers in the subgraph.
7. **GMACs** - Shown for TIDL subgraphs only. TVM subgraphs show `-`.
8. **EVM Inference Timing** - Time measured per frame.
9. **infer_time_subgraph_ms** - Time spent inside the subgraphs.
10. **infer_time_core_ms** - Core runtime time. Core minus subgraph is the input/output copy time.
11. **infer_time_invoke_ms** - Wall-clock time of the whole inference call.

**When are the cycle values filled?**

| Layers | Filled by | Needs |
|--------|-----------|-------|
| TIDL layers on a PC | `compile` / `inspect` | Nothing extra (estimated) |
| TVM-generated layers (total cycles) | `infer` on the EVM | `--debug_level 2` or `3` |
| TIDL layers on the EVM (measured) | `infer` / `evaluate` on the EVM | `--debug_level 2` or `3` |

On a PC (host emulation) the TVM layers have no cycle values, because they are not hardware numbers; only an EVM run fills them. Without the debug level, the TVM layers and the EVM cycles stay empty and the tab keeps the PC estimates.

---

**Note:** Performance metrics from a PC run are **estimated values**. Actual hardware performance may vary based on memory bandwidth, cache behavior, pipeline efficiency, and multi-core utilization.

---

##### 4️⃣ **Analysis Tab**

![Analysis Tab](assets/analysis.png)

⚠️ **The SNR, Histogram and Scatter Plot are visible only after the `inspect` command.** They compare TIDL (8 bits) with ONNX (32 bits), so they need the extra runs that `inspect` does. After `compile` or `infer` alone these cells show "No activation data present".

1. **Layer Analysis** - One table with the layers of **all subgraphs** together.
2. **Layer count** - Number of layers and subgraphs (here 40 layers across 2 subgraphs).
3. **Plot tips** - Hover a plot for exact values, Ctrl + scroll to zoom, drag to pan.
4. **Search** - Filters the layers.
5. **Column headers** - Click a header to sort.
6. **Properties** - Layer parameters (kernel, stride, channels, ...).
7. **SNR (dB)** - Signal-to-noise ratio of the layer, TIDL vs ONNX. Higher is better.
8. **Histogram** - Activation values of ONNX (32 bits) in red and TIDL (8 bits) in blue. Overlapping bars mean good quantization.
9. **Scatter Plot** - ONNX value (x) against TIDL value (y). Points on the `y = x` line mean a match. The R² value is in the legend.
10. **No activation data present** - Layers with no ONNX counterpart to compare (for example the input DataLayer, or a fused layer whose output is compared on the next layer).

| Column | Meaning |
|--------|---------|
| **#** | Row number |
| **Layer #** | Layer number inside its subgraph |
| **Subgraph** | Subgraph the layer belongs to |
| **Layer Name**, **Layer Type** | TIDL layer name and type |
| **Properties** | Layer parameters (kernel, stride, ...) |
| **SNR (dB)** | Signal-to-noise ratio of the layer, TIDL vs reference |
| **Histogram** | Activation histogram, TIDL vs reference |
| **Scatter Plot** | Activation scatter plot, TIDL vs reference |


---
## What Does `inspect` Command Do?

The `inspect` command is a **complete analysis pipeline** that runs multiple stages:

```
┌─────────────────────────────────────────────────────────┐
│ Stage 1: Compile with TIDL (8-bit quantization)         │
│  → Optimizes model for C7x DSP acceleration             │
│  → Generates subgraph partitioning                      │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│ Stage 2: Run Inference with TIDL                        │
│  → Processes your dataset through compiled model        │
│  → Captures per-layer activations                       │
│  → Measures performance (time, memory, cycles)          │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│ Stage 3: Compile without TIDL (Reference)               │
│  → Standard ONNX Runtime compilation                    │
│  → Used as ground truth for accuracy comparison         │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│ Stage 4: Run Inference without TIDL                     │
│  → Processes same dataset through reference model       │
│  → Captures reference activations                       │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│ Stage 5: Compile with TIDL (32-bit)                     │
│  → Higher precision variant for comparison              │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│ Stage 6: Run Inference with TIDL (32-bit)               │
│  → Captures 32-bit activations                          │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│ Stage 7: Compare & Analyze                              │
│  → Calculates SNR (Signal-to-Noise Ratio)               │ 
│  → Identifies quantization issues                       │
│  → Generates performance statistics                     │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│ Stage 8: Generate Interactive HTML                      │
│  → Embeds all data into self-contained HTML             │
│  → Compresses activation data for efficiency            │
│  → Creates interactive visualizations                   │
└─────────────────────────────────────────────────────────┘
```

**Key Point:** You don't need to run `compile` or `infer` separately - `inspect` does everything automatically!

##### Other Commands Also Update the Report

`inspect` is not the only command that touches the report. These commands also generate or update `modelinspector.json` and `modelinspector.html`:

| Command | What it does with the report |
|---------|------------------------------|
| `compile` | Generates the JSON from the compile artifacts, then the HTML |
| `infer` | Updates the existing JSON with the inference performance (EVM runs), then regenerates the HTML |
| `evaluate` | Same as `infer`, and also adds the accuracy to the JSON |
| `compile+infer` | Generates the JSON and HTML after compile |
| `compile+evaluate` | Generates the JSON and HTML after compile and evaluate |

Only `inspect` runs the extra TIDL, no-TIDL and 32-bit passes that give the per-layer activation comparison and SNR metrics. The other commands report what they already have: the layer mapping, and the performance and memory from the compile or the run.

To skip the report in any of these commands, pass `--no_inspector`.

---

## Output Files and JSON Structure

`inspect` writes two files into the `inspect/` folder: `modelinspector.json` (all the data) and `modelinspector.html` (the viewer built from it). The JSON can be used on its own by other tools. An empty copy of the structure is in `docs/modelinspector_template.json`, and a filled example is in `unified_schema_v1_final.json`.

```
modelinspector.json
├── metadata                      model-level information
├── model.onnx.layers             one entry per ONNX node
└── runtime.subgraphs             one entry per accelerator / TVM subgraph
    └── <subgraph_name>.layers[]  one entry per runtime layer
```

##### `metadata`

| Field | Meaning |
|-------|---------|
| `model_name`, `task_type` | Model identity and task |
| `target_device` | Device the model was compiled for (one per report, e.g. `AM62A`) |
| `inputs`, `outputs` | `{name, shape, dtype}` of the model inputs and outputs |
| `accuracy`, `infer_time` | Filled after an EVM run; empty before |

##### `model.onnx.layers.<node_name>`

| Field | Meaning |
|-------|---------|
| `name`, `type` | ONNX node name and operator type |
| `input_details`, `output_details` | Per tensor: `tensor_name`, `shape`, `dtype`, `is_constant` (inputs also have `param_name`) |
| `attributes` | ONNX node attributes (kernel shape, strides, ...) |
| `runtime_assignment` | Where the node runs (see below) |

`runtime_assignment`:

| Field | Meaning |
|-------|---------|
| `assigned_runtime` | `tidl_rt` (C7x accelerator), `tvm_rt`, or `arm` (CPU) |
| `subgraph_name` | Subgraph the node belongs to, using the same key as `runtime.subgraphs` (e.g. `tidl_0`); empty for ARM nodes |
| `diagnostic_info` | Reason the node was not accelerated (shown in the node details), otherwise `null` |

##### `runtime.subgraphs.<subgraph_name>`

| Field | Meaning |
|-------|---------|
| `runtime` | `tidl_rt` or `tvm_rt` |
| `subgraph_id`, `tensor_bits`, `total_gmacs`, `num_layers` | Subgraph summary |
| `performance_source` | `pc_simulation` (estimated) or `evm_hardware` (measured) |
| `inputs`, `outputs` | Subgraph boundary tensors |
| `layers` | List of layers (below) |

##### `layers[]`

| Field | Meaning |
|-------|---------|
| `layer_id`, `layer_type`, `layer_name`, `tensor_bits` | Layer identity |
| `onnx_mapping` | `onnx_node_indices` and `onnx_node_names` this layer was built from (several nodes when fused) |
| `inputs`, `outputs` | Per tensor: `node_id`, `name`, `type`, `tensor_name`, `shape` |
| `gmacs`, `parameters` | Compute cost and layer parameters |
| `performance` | `proctime_us`, `kernel_cycles`, `core_loop_cycles`, `layer_cycles`, `io_cycles`, and `memory` (`msmc_kb`, `ddr_kb`, `total_kb`) |
| `activation_data` | `histogram` and `scatter` for the comparison plots, `metrics` (`snr_db`, `mean_abs_diff`, `median_abs_diff`, `max_abs_diff`; `null` until computed), and `bin_files` (`tidl` and `notidl` trace file paths) |

A value that was not measured is `null`, not zero.

---


## Requirements

##### TIDL Tools Version

⚠️ **Critical Requirement:** TIDL Tools **11.02 or later**

**Why?**
- TIDL Tools 11.02+ generates **HTML** subgraph files
- Older versions (11.01, 11.00) generate **SVG** files (incompatible with Model Inspector)

**Check your version:**
```bash
tidlrunner-cli --version
```

**If you have version < 11.02:**

You'll see this error:
```
ERROR: TIDL Tools Version Incompatibility

Found SVG subgraph files instead of HTML files

Your TIDL Tools version (< 11.02) generates SVG files for subgraphs.
Model Inspector requires HTML files which are only available in TIDL Tools 11.02+

Solution:
  1. Upgrade to TIDL Tools version 11.02 or later
  2. Recompile your model
  3. Run the inspect command again
```


##### Browser Compatibility

| Browser | Support |
|---------|---------|
| Chrome/Chromium | ✅ Fully supported (recommended) |
| Firefox | ✅ Fully supported |
| Edge | ✅ Supported |


--- 
