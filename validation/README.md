# CTG Challenge validation

Download both archives here, run your models locally and upload **one `submission.zip`** to **Development Validation** on [Codabench](https://www.codabench.org/competitions/18457/). You can download the archives without cloning the training data or opening the Codabench Files tab.

## 1. Download the two archives

| Download | Size | Contents |
| --- | ---: | --- |
| [Starting Kit](https://github.com/wenlizeng/ctg-agent-fetal-assessment-baseline/raw/refs/heads/main/validation/kit/participant_local_validation_kit.zip) | 2,308,943 bytes | Submission runner, adapter template, input manifests, Agent requests and documentation |
| [Public Data](https://github.com/wenlizeng/ctg-agent-fetal-assessment-baseline/raw/refs/heads/main/validation/data/public_validation_signals.zip) | 931,263,996 bytes | Validation DUS recordings and FHR signals for Tasks 1–4 |

Save both ZIPs in the same empty working directory. You can also open the [kit file](kit/participant_local_validation_kit.zip) and [signal file](data/public_validation_signals.zip) on GitHub and choose **Download raw file**. Use [SHA256SUMS](SHA256SUMS) to check the downloads.

If you already cloned this repository and the signal ZIP is a small text file, install [Git LFS](https://git-lfs.com/) and run the following commands from the repository root. Then copy both ZIPs from `validation/kit/` and `validation/data/` into your working directory.

```bash
git lfs install
git lfs pull --include="validation/data/public_validation_signals.zip"
```

## 2. Connect your models and Agent

From the directory containing both ZIPs, use the Python environment with your model dependencies installed.

```bash
python -m zipfile -e participant_local_validation_kit.zip kit
python -m zipfile -e public_validation_signals.zip signals
```

Keep `kit/validation_input.zip` zipped. The runner reads its manifests and questions directly. The `kit/` and `signals/` directories must be siblings for the default command.

Copy `kit/my_adapter.example.py` to `kit/my_adapter.py`. Replace the placeholders with your `task1`, `task2`, `task3`, `generate_report` and `create_agent` implementations. The Agent returned by `create_agent()` must implement `run_turn(session, observation)`.

The kit includes `PARTICIPANT_RUNNER.md`, `PARTICIPANT_QUICKSTART_CN.md` (中文快速入门), `AGENT_INTERFACE_V3.md`, `SUBMISSION_FORMAT.md` and `evaluation.md`.

## 3. Generate and submit

Run this command from the directory containing `kit/` and `signals/`.

```bash
python kit/participant_submission_runner.py --output submission.zip
```

The runner asks the Agent questions first. After `Starting Agent 90/90`, it still needs to run the independent predictions and the end-to-end pipeline. Wait for **`Wrote submission.zip`**. A complete run has 90 consultations and 124/124 turn answers. The answer count measures coverage. Codabench calculates the scores.

Upload only `submission.zip`. Keep `submission.diagnostics.jsonl` local. Review any logs in the ZIP for private information before uploading. Reference labels stay with the organizers.

## Schedule and scoring

- **Validation window** — December 23, 2026, 00:00 UTC through February 15, 2027, 23:59 UTC.
- **Submission limit** — Each organization shares 3 submissions per day and 120 in total. Participants without an organization have individual limits.
- **Overall ranking** — Task 4 combines 90% end-to-end prediction and 10% Agent task success. Tasks 1–3 receive independent scores. Include all four tasks in every submission.

See **Evaluation**, **Submission Format** and **Terms** on the [competition page](https://www.codabench.org/competitions/18457/#/pages-tab) for the full rules.
