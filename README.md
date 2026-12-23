# CTG Agent Challenge Baseline

## Task 3 branch

Standalone Task 3 uses [V6 chase](task3/README.md) with the balanced setting by default.
It accepts a single 20-minute FHR and runs the public Task 2 and Task 3 networks locally.
It can run before teammates finish Tasks 1 and 2. Task 4 is unchanged.
On a reused development split, [chase](task3/results/chase.json) reached AUROC 0.84830
versus 0.83723 for the released checkpoint and 0.84457 for [V5](task3/V5.md).
The public networks may have seen these records. These are local research scores.
The [V9 single-window model](task3/V9.md) reached 0.85263 (+1.84%) and 0.82563 on early windows.
V9 includes source and aggregate results. Generate its checkpoints locally before using `--task3-model minute`.
Training uses paired windows to learn the missing risk distribution. Prediction uses only the supplied FHR.
The [V8 single-window kernel](task3/V8.md) reached 0.85130 (+1.68%).
Use `--task3-model tangent` with the deep, joint and future weights in the same folder.
A separate training study reached 0.87983 with two overlapping windows. This uses 30 minutes of evidence
and is isolated from the competition runner pending clarification of the input rules.
The [V7 conditional blend](task3/results/gate.json) reached 0.85064 (+1.60%).
Run it with `--task3-model gate` and keep the deep, joint and future weights in the same folder.
The [V7 joint readout](task3/results/joint.json) reached 0.84923 on that same split
(+1.43% relative to the public replay). It was picked after inspecting individual results.
Use `--task3-model joint` for this lightweight readout, which also loads the public flow weights.
Use `--task3-model deep` for the [calibration-selected V7 ensemble](task3/results/deep.json)
at 0.84870. The [future student](task3/results/future.json) at 0.84902 uses a second
view only in training. Run it with `--task3-model future`. No single-window model met the 5% or 15% relative AUROC target.
Use `--task3-model pooled` for the exploratory pooled variant, `rank` or `rank_direct`
for V5 and `focus` for [V4](task3/V4.md).
Use `--task3-operating-point neutral` for unshifted scores or `recall` for higher sensitivity.
Use `--task3-model combined` for [v3](task3/V3.md), `refined` for its alternative or `hybrid` for v2.
Use `--task3-model events` to exclude the released Task 3 classifier or `--task3-model multiscale` for v1.
The remaining sections describe the upstream baseline. Append `--task3-model baseline`
to the original Task 3 command to reproduce it. Task 4 still uses the upstream flow checkpoint.

```bash
python -m ctg_baseline.run task3 --input-root data --manifest data/task3/manifests/train.csv --output-root output --device cpu
```

## Update Notes

**December 23, 2026 — Validation data and submission runner**

Download the [Starting Kit](validation/kit/participant_local_validation_kit.zip) and [Public Data](validation/data/public_validation_signals.zip) from GitHub. The [validation guide](validation/README.md) explains how to connect your models and Agent, run the validation workflow and generate one `submission.zip` for all four tasks. The training data remain in [`data/`](data/).

Submit your results under **Development Validation** on [Codabench](https://www.codabench.org/competitions/18457/). Each organization shares a limit of **3 submissions per day and 120 in total**. Participants without an organization have individual limits.

**November 3, 2026** — Added parsing code and documentation for Task1 `.fetal` labels.

- [ctg_baseline/io.py](ctg_baseline/io.py): Parsing code.
- [data/FETAL_FORMAT.md](data/FETAL_FORMAT.md): Format documentation.
- [examples/read_task1_label.py](examples/read_task1_label.py): Loading example.

**November 2, 2026** — Updated the baseline release with a Qwen-driven Task4 tool-use loop. Qwen interprets the request, selects eligible tools, observes their outputs, and decides whether to continue or finish. The release also includes the Qwen2.5-1.5B-Instruct LoRA adapter, task checkpoints, model download guidance, and reproduction steps.

Official baseline for **Agent-Based Model for Fetal Well-being Assessment through Cardiotocography**.

The task models are trained using the challenge training data. A local **Qwen2.5-1.5B-Instruct model with a CTG LoRA adapter** interprets English requests and controls the Task4 tool loop: it selects the next eligible tool, reads structured tool observations, and decides when the requested objective is complete. The Python executor validates tool availability and runs only registered tools. Task4 produces a structured JSON report and an English assessment report.

```text
Task1: DUS -> FHR reconstruction
Task2: FHR -> baseline, acceleration, and deceleration segmentation
Task3: FHR + Task2 probabilities -> fetal risk probability
Task4: DUS -> Task1 -> Task2 -> Task3 -> assessment report
```

## 1. Installation

```bash
git clone https://github.com/wenlizeng/ctg-agent-fetal-assessment-baseline.git
cd ctg-agent-fetal-assessment-baseline
```

Use Python 3.10 and install [PyTorch](https://pytorch.org/get-started/locally/) for your CUDA environment, followed by the baseline dependencies:

```bash
python -m pip install -r requirements.txt accelerate==1.1.1
```

Run the following commands from the repository root.

## 2. Data and model files

Place the challenge training dataset under `data/`, following the [dataset directory structure](data/README.md). File paths in the manifests are relative to `data/`.

Task1 reference FHR labels are stored in binary `.fetal` files. See the [format and loading guide](data/FETAL_FORMAT.md) for `load_fetal_fhr`, valid-sample handling, and CSV export. Inspect a training pair with `python -m examples.read_task1_label`.

The trained task checkpoints and CTG LoRA adapter are included in the repository under `checkpoints/` and `models/qwen_lora/`:

```text
repository-root/
|-- ctg_baseline/
|-- checkpoints/
|   |-- task1_autofhr.pt
|   |-- task2_light_unet.pt
|   |-- task3_fused_native.pt
|   `-- task3_fused_flow.pt
|-- models/
|   |-- qwen/
|   `-- qwen_lora/
|       |-- adapter_config.json
|       `-- adapter_model.safetensors
|-- data/
|   |-- task1/manifests/train.csv
|   |-- task2/manifests/train_windows.csv
|   |-- task3/manifests/train.csv
|   `-- task4/manifests/train.csv
`-- output/
```

| Checkpoint | Purpose |
|---|---|
| `task1_autofhr.pt` | Reconstruct FHR from DUS |
| `task2_light_unet.pt` | Segment baseline, acceleration, and deceleration |
| `task3_fused_native.pt` | Task3 classification using FHR supplied by the Task3 dataset and Task2 probabilities |
| `task3_fused_flow.pt` | Task4 classification using Task1-reconstructed FHR and Task2 probabilities |
| `adapter_model.safetensors` | CTG-specific Qwen LoRA adapter |

The two Task3 checkpoints share the same model architecture but use different trained weights. The Task3 checkpoint is trained on FHR supplied with the Task3 dataset; the Task4 checkpoint is adapted to FHR reconstructed by Task1. The runner automatically selects the checkpoint for the requested workflow.

## 3. Download Qwen

Download the base model from the official [Qwen2.5-1.5B-Instruct repository](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct):

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen2.5-1.5B-Instruct', revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306', local_dir='models/qwen')"
```

Keep the downloaded model weights, configuration, and tokenizer files together in `models/qwen/`. Inference loads Qwen and the CTG adapter locally.

## 4. Run the baseline

Run an individual task or the complete Task4 workflow:

```bash
python -m ctg_baseline.run task1 --device cuda --output-root output/task1
python -m ctg_baseline.run task2 --device cuda --output-root output/task2
python -m ctg_baseline.run task3 --device cuda --output-root output/task3
python -m ctg_baseline.run task4 --device cuda --llm-model models/qwen --lora-adapter models/qwen_lora --output-root output/task4
```

Each command processes its training manifest. To use another manifest, supply `--manifest PATH --input-root DATA_DIRECTORY`. Use `--device cpu` for CPU inference.

For a single-case example, run the following in PowerShell:

```powershell
New-Item -ItemType Directory -Force output | Out-Null
Import-Csv data/task4/manifests/train.csv | Select-Object -First 1 | Export-Csv output/task4_one.csv -NoTypeInformation -Encoding UTF8
python -m ctg_baseline.run task4 --manifest output/task4_one.csv --input-root data --output-root output/example --device cuda --llm-model models/qwen --lora-adapter models/qwen_lora
```

Task4 results are saved under the selected output directory:

```text
task4/
|-- artifacts/<record_id>.npz    # FHR, segmentation probabilities, and labels
|-- reports/<record_id>.json    # structured report
|-- reports/<record_id>.txt     # English report
|-- predictions.jsonl          # risk predictions
`-- agent_trace.jsonl           # agent decisions and tool calls
```

## 5. Use English instructions

Start an interactive session with a training DUS recording (PowerShell):

```powershell
$case = Import-Csv data/task4/manifests/train.csv | Select-Object -First 1
$dus = Join-Path (Resolve-Path data).Path $case.wav_path
python -m ctg_baseline.chat --input $dus --input-kind dus --record-id $case.record_id --device cuda --llm-model models/qwen --lora-adapter models/qwen_lora --output output/chat
```

Example requests:

```text
Reconstruct FHR from this Doppler ultrasound recording.
Segment the FHR into baseline, acceleration, and deceleration.
Assess fetal risk for this recording.
Generate a complete CTG assessment report.
exit
```

The Agent reuses intermediate outputs within the session. For FHR input, use `--input-kind fhr` and a 4,800-sample, 4 Hz FHR file in NPY, NPZ, CSV, or `.fetal` format. Add `--request "Assess fetal risk for this recording."` to run one request and exit.

## Contact

[wenlizeng7461@gmail.com](mailto:wenlizeng7461@gmail.com)
