# Model Card

## Standalone Task 3 on this branch

The default Task 3 runner uses `checkpoints/task3_focus.pt` with the released
`task2_light_unet.pt` and `task3_fused_native.pt` on a single 20-minute FHR signal.
The selected model combines multi-instance attention, a bidirectional recurrent network,
trajectory features, a waveform patch encoder and the released native classifier.
The low-variability specialists and auxiliary prediction of unobserved context were
tested separately. Inference requires no adjacent windows, labels or teacher inputs.
The balanced setting adds 0.20 to the log odds before applying the 0.5 cutoff.
This reduces misses and increases false positives on a reused local development split.
The output is a competition score and cannot be interpreted as calibrated clinical risk.
The low-variability subgroup uses a training-set median for this analysis only.
The events variant omits the released Task 3 classifier. Both use a local sampling
pattern for context and fall back to a neutral input on unknown patterns.
Distribution shifts in acquisition or window alignment can affect performance.
The [method and evaluation notes](task3/README.md) describe overlap grouping, reuse
of the development holdout, potential upstream training exposure and full-data refits.
There is no independent test score for the packaged full-data models.
The upstream descriptions below apply to `--task3-model baseline` and the
unchanged Task 4 agent. This competition model is for research use only.

## Intended use

This package is the executable reference baseline for four CTG challenge tracks. It includes three signal-processing tools and a local Qwen agent that routes English requests, calls the tools, and prepares structured reports. The Task4 rule controller is retained as a comparison option.

## Components

| Component | Input | Output | Checkpoint |
|---|---|---|---|
| Task1 tool | DUS waveform | reconstructed 4 Hz FHR | `task1_autofhr.pt` |
| Task2 tool | 20-minute 4 Hz FHR | baseline/acceleration/deceleration probabilities and labels | `task2_light_unet.pt` |
| Task3 dataset-input tool | FHR supplied by the Task3 dataset + Task2 probabilities | abnormality probability and class | `task3_fused_native.pt` |
| Task4 reconstructed-input tool | Task1-reconstructed FHR + Task2 probabilities | abnormality probability and class | `task3_fused_flow.pt` |
| Rule agent | tool outputs and quality state | structured JSON, English report and execution trace | deterministic rules |
| Qwen agent (default Task4) | English request and tool observations | tool calls and evidence-based English report | Qwen2.5-1.5B-Instruct with CTG LoRA adapter |

Task2 uses a three-channel softmax output. Task3 uses a single-logit sigmoid classifier; the exported `risk_probability` is the probability of class 1, and `risk_class` uses a fixed threshold of 0.5.

## Validation results

On the official validation set, the Qwen-driven Task4 baseline achieved a Task4 Score of 0.697321, an E2E Score of 0.713333, and a Report Score of 0.633273 using the organizer's scoring implementation.

## Agent behavior

Qwen interprets the requested goal and selects the next eligible registered tool from the current state and structured observations. After each tool returns, Qwen can choose another eligible action or finish once the goal is satisfied. The Python executor validates prerequisites, restricts execution to registered tools, reuses completed outputs, and records the decisions and tool results in an action trace. Structured report fields and event intervals are grounded in tool outputs. A deterministic rule-based controller remains available with `--agent rule`.

## Important limitations

- Task1–Task3 use separately trained models. Task3 dataset-input and Task4 reconstructed-input workflows use different checkpoints.
- Qwen base weights are downloaded separately from the official Qwen2.5-1.5B-Instruct model repository; the CTG LoRA adapter is included under `models/qwen_lora/`.
