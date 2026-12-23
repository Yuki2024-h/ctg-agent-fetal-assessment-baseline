# Task 4 Flow (`task4_flow`) — Upgraded Risk Classifier for Task 1-Reconstructed FHR

Zero-leakage upgrade for the Task 4 staged pipeline (`DUS -> Task1Tool -> Task2Tool -> Task3Flow -> Report`), built on top of `task3_next` and verified strictly out-of-fold on **299 real Task 4 `.wav` recordings** (`t4_00001..t4_00299`, `pos=110 [36.8%]`) reconstructed through official `task1_autofhr.pt` + `task2_light_unet.pt`.

## 1. Root-Cause Findings

1. **Official `task1_autofhr.pt` nonlinear collapse on real Task 4 DUS (`N=299`)**:
   - Near-zero missing rate (`0.000`), `MAE=4.38 / RMSE=6.62 bpm` (`p90=12.06`), `bias=+1.81±3.22`, `err_ac1=0.9485`, `|err|>10/20/40 = 8.84% / 2.78% / 0.77%`, `lin_d2=0.3569`.
   - Below `115 bpm` (deep decelerations / bradycardia), `task1_autofhr.pt` collapses toward `~145±15 bpm` (`mean_err=+46.25 bpm`; `dev [-60,-25)` retention ratio `0.02`, `sd=14.30`), reducing `Task 2` deceleration probability from `0.1790` to `0.0519`.
2. **Official `Task3Tool` z-score bottleneck**:
   - `official/ctg_baseline/tools.py` standardizes `(fhr - mu) / (sd + 1e-8)`, discarding amplitude/variability signals that are top predictors on real Task 1 outputs (`all_q99=0.8490`, `all_tachy160=0.8281`, `t1_sd=0.8058`, `t1_ad1=0.7639`).
3. **Sim-to-real invariance**:
   - Dropping flatline/exact-equality/quantization features (`nat_d2_flat`, `t1_flat_d1_frac`, `t1_lin_d2_frac`, shifted `+45~+253σ`) and `<5 s` micro-texture features leaves **1,211 ultra-macro (`>=5 s`) invariant features**.
   - On-the-fly GPU nonlinear `Task1Tool` augmentation (`sim_task1.py`, `flow_models.py`) enabled `inc_flow_phys` (**0 real Task 1 training rows**) to beat official `off_flow` directly.
4. **Strict overlap-free 5-fold Group CV**:
   - `0/3,016` 5-min exact overlaps between Task 3 and Task 4.
   - `2,925/3,016` independent Task 4 groups (5 multi-row clusters merged; `0` cross-overlap between `t4_00001..t4_00299` and remaining records).

## 2. Verified OOF Results on 299 Real Task 4 DUS Recordings (`runs/final_flow_report.json`)

| Model | Zero Overlap | In-Fold Real T1 Rows | `AUC` | `AP` | `F1@0.5` | `nMCC@0.5` | `Brier` |
|---|---|---|---|---|---|---|---|
| `scratch_exact_flow` (official 80K arch) | Yes | 0 | `0.70741` | `0.60020` | `0.52475` | `0.64391` | `0.21966` |
| `off_native` (`task3_fused_native.pt`) | No | 0 | `0.78701` | `0.67249` | `0.38667` | `0.64551` | `0.19450` |
| `off_flow` (`task3_fused_flow.pt`, baseline) | No (T4-trained) | All 3,016 | `0.85681` | `0.78998` | `0.70796` | `0.76561` | `0.19804` |
| `inc_flow_phys` | Yes | 0 | `0.86085` | `0.79483` | `0.72028` | `0.76955` | `0.20413` |
| `rich4hz_flow_realft` | Yes | 239 | `0.86801` | `0.82248` | `0.72961` | `0.78011` | `0.14099` |
| `ultra_macro__um_et_w12` | Yes | 239 | `0.87537` | `0.82677` | `0.70940` | `0.76311` | `0.14139` |
| `inc_flow_realft` | Yes | 239 | `0.87720` | `0.82389` | `0.76033` | `0.80335` | `0.14496` |
| `NN_FLOW_ENS` (`EQ_AVG`, pure PyTorch) | Yes | 239 | `0.87330` | `0.82053` | `0.73307` | `0.77875` | `0.15173` |
| `HYBRID_FLOW_ENS` (nested NLL / CAL05) | Yes | 239 | `0.88134` / `0.88692` | `0.83292` / `0.84157` | `0.75325` | `0.80016` | `0.13205` / `0.13473` |
| **`HYBRID_FLOW_ENS` (`EQ_AVG`, 0-param)** | **Yes** | **239** | **`0.88754`** | **`0.84321`** | **`0.75630`** | **`0.80072`** | **`0.13580`** |

- vs `scratch_exact_flow` (2,000-resample bootstrap): `dAUC=+0.17393 [+0.12404, +0.22872]`, `dF1=+0.22849 [+0.15101, +0.31128]`, `dnMCC=+0.15625 [+0.09859, +0.21310]`, est. Task 4 score delta **`+0.127`** (fixed Task 2).
- vs released `off_flow` (T4-trained): `dAUC=+0.02453 [-0.00233, +0.05281]`, `dF1=+0.04528 [-0.00119, +0.09664]`, `dnMCC=+0.03454 [-0.00347, +0.07494]`, `dBrier=-0.06598`, est. Task 4 score delta **`+0.024`** (`+0.026` with `EQ_AVG`).
- `build_report` schema & conclusion consistency: **`299/299 PASS (100%)`**.

## 3. Drop-In Interface

```python
from task4_flow.flow_tool import UpgradedTask4FlowTool

tool = UpgradedTask4FlowTool(device="cuda", mode="nn")       # pure PyTorch 7x5-fold (included .pt weights)
# or mode="hybrid" after training local tabular bundles (train_macro_ultra.py / train_um_realboost.py)
out = tool.run(fhr_values, task2_probabilities)
# -> {"risk_probability": float, "risk_class": int(risk_probability >= 0.5)}
```

Strictly single-window inference: `(4800,) FHR + (3, 4800) Task 2 probs` only (no record IDs, no UC, no neighbor pairing).

## 4. What Is Committed vs Regenerable Locally

- **Committed on `task4-flow` branch**: all 18 Python scripts, `README_TASK4_FLOW.md`, all `runs/*.json` reports (including `final_flow_report.json` & `final_flow_weights.json`), all compact `runs/*_oof.npz` prediction arrays, and the 30 winning PyTorch neural checkpoints (`inc_flow_realft`, `pat_flow_realft`, `spec_flow_realft`, `rich4hz_flow_realft`, `inc_flow_phys`, `pat_flow_phys`).
- **Excluded (large / regenerable locally)**: `cache/` datasets & feature caches, and `runs/*.pkl` scikit-learn/GBDT bundles (some > 100 MB, exceeding GitHub's non-LFS file limit; regenerate via `train_flow_macro_tab.py`, `train_macro_ultra.py`, and `train_um_realboost.py`).

## 5. Reproduction & Next Steps

1. Pull real Task 4 `.wav` files via `git lfs pull` and run `build_real_dus_eval_gpu.py`.
2. Build physics-calibrated regime caches: `prepare_t4_cache.py`, `prepare_phys_v2.py`.
3. Train neural & ultra-macro tabular models: `train_flow_nn.py`, `train_flow_macro_tab.py`, `train_macro_ultra.py`, `train_um_realboost.py`.
4. Evaluate & save ensemble weights: `final_flow_eval.py`.
5. **Highest-leverage future gain**: rebuild all 3,016 Task 4 `.wav` files on GPU and retrain Task 1 (`task1_autofhr.pt`) to eliminate the `<118 bpm` collapse.
