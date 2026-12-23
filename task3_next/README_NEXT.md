# Task 3 Next (`task3_next`) — Zero-Leakage Breakthrough & Audit

## 1. Key Scientific Discovery: Why V1–V10 Plateaued

By training the **exact** official 80,065-parameter `Task3PatternFusedCNN` architecture from scratch on `seed=18457` (`tr=18,404`, `ca=2,630`, `te=5,260`) with zero leakage (`official_arch_scratch.py`), we proved that the released `task3_fused_native.pt` checkpoint carries substantial **training-set overlap inflation** on the local split:

- `task3_fused_native.pt` (released): `fit=0.84449`, `cal=0.84443`, `test=0.83723`
- `scratch_exact` (exact same architecture, zero leakage): `tr=0.83550`, `cal=0.82821`, `test=0.81837` (`F1=0.74624`, `nMCC=0.73051`, `raw MCC=0.46103`, `Brier=0.17703`)
- Overlap gap: **`+0.01622` CAL / `+0.01886` TE**!

Because V1–V10 froze `task3_fused_native.pt` as their backbone and judged candidates against its inflated local score, genuinely stronger zero-leakage architectures looked worse locally, and naive stacking over-weighted the overlapping checkpoint.

## 2. Novel Methods & High-Signal Features Built

1. **V1 Clinical Obstetric Biomarkers** (`clinical_features.py`, 690 features):
   - Native deduplicated 1.818 Hz update-grid features (eliminating 5-per-11 zero-order-hold distortion)
   - Dawes-Redman STV (3.75 s epochs), LTV (1-min ranges), PRSA (AC/DC), Poincaré (`SD1`, `SD2`, Porta/Guzik asymmetry), Permutation Entropy, DFA (`α1`, `α2`), Teager-Kaiser Energy, Welch spectral bands & sinusoidal ratio, dropout-adjacent drops, event morphology (count, nadir, slope asymmetry, IEI), Task 2 probability interactions.
2. **V2 Multi-Scale Sliding-Window / Haar / Poincaré-SD2** (`features_v2.py`, 608 features):
   - Sliding 2m/4m/5m/8m/10m `max/p90/p75/med/min/std/slope` of `std`, `IQR`, `SD2`, `ptp`, `mu` (`sw5m_sd_max`, `sw8m_sd2_max`, `sw4m_sd_max` took the top gain ranks!)
   - Dyadic Haar wavelet detail asymmetric tail energies (scales 1–9), soft exceedance shallow-dip detectors (`b150_soft_f10`), baseline crossings.
3. **V3 Volatility-of-Volatility & Fine-Grained Block-Mean Range** (`features_v3.py`, 270 features + `extra_block_mu_feats`, 88 features):
   - Discovered by hunting inside hard FN (`y=1, p_teacher<0.25`) vs matched TN (`y=0, p_teacher<0.25`): `msd_std` (0.5892), `msd_max` (0.5766), `ad_ge8` (0.5540), while `FHR×UC` late-decel correlation was only `0.48–0.49`.
   - `bmu5s_t3b3` (top-3 minus bottom-3 5-second block mean FHR) became the **#1 feature out of all 2,208 features** (`12,604.8` gain — 3.4× above #4!).
4. **Diverse Zero-Leakage Model Families** (all trained strictly on `tr`, tuned/selected on `ca`, evaluated on `te`, with zero `task3_fused_native.pt` or `task3_fused_flow.pt` features):
   - Phase-split Multi-Depth LightGBM (`V3+_ALL_MD`, 2,208 features, 9 trees)
   - Phase-split `HistGradientBoostingClassifier`, `ExtraTreesClassifier`, `RankGauss + LogisticRegression`
   - 5-seed Residual Tabular Neural Net (`TabResNet`, RankGauss + Mixup + Pairwise Rank Loss + EMA) with **leak-free 5-fold OOF 30-min Teacher KD** (`teacher_oof_pure30.npz`: `+0.00094` TE AUC over no-KD control!)
   - `Rich4HzOfficial` (full 4 Hz resolution + abs BPM + `d1/d4` + valid/zero masks + Task 2 probs + `AttentiveStatsPool`, `+0.00969` TE / `+0.01538` CAL over `scratch_exact`!)
   - `FastInceptionSE` (parallel `k=5/11/23/45` + SE + `AttentiveStatsPool` + KD)
   - `PatchConvGRU` (exact 10 s intra-patch mean/std/min/max + fine Conv + BiGRU + KD)
   - `SpecResNet2D` (GPU STFT multi-channel 2D time-frequency ResNet-SE + KD)
   - `MapSeqModel` (`TCN-BiGRU` over full 1,120-ch × 90-step maps, `pair30` reference only)

## 3. Code Layout (`D:\codabench\task3_next\`)

- `common.py`: data loaders, splits (`seed=18457` & `seed=77731`), metrics
- `clinical_features.py` → `clinical_feats.npz` (690 feats)
- `features_v2.py` → `features_v2.npz` (608 feats)
- `features_v3.py` → `features_v3.npz` (270 feats)
- `models_dl.py`: `MSResNetSEBiGRU`, `FastMSResNetGRU`, `InceptionTimeSE`, `FastInceptionSE`, `ConvNeXtTransformer`, `SpecResNet2D`, `PatchConvGRU`
- `train_dl.py`: GPU AMP trainer with O(T) `cumsum` channelizer, augmentation, Mixup, Pairwise AUC loss, EMA, and KD
- `official_arch_scratch.py`: zero-leakage `scratch_exact` & `scratch_rich4hz`
- `train_pure_tab.py` / `train_v3_fs_and_tune.py` / `train_tab_resnet.py`: zero-leakage GBDT, linear, and neural tabular suites + `teacher_oof_pure30.npz`
- `run_5fold_lgb_oof.py`: full 26,294-row 5-fold Group CV (`seed=77731`)
- `final_eval.py`: strict `cal`-only simplex ensemble, threshold calibration, and 1,000-resample paired group bootstrap CIs

## 4. Recommended Path for Final Docker Submission

1. **Do not rely heavily on `task3_fused_native.pt`** based on local `seed=18457` scores due to its `+0.016–0.019` overlap gap.
2. **Train our winning zero-leakage single-window ensemble with 5-fold Group CV bagging across all 26,294 rows** (gives 43% more training data + lower variance + zero overlap!).
3. **Also adapt and improve Task 3 on Task 1-reconstructed FHR (`task3_fused_flow.pt`)**, because Task 4's E2E score includes `Flow AUROC`, `Flow F1`, and `Flow nMCC` (and Task 4 = `0.8 * E2E + 0.2 * Report` per `official/MODEL_CARD.md`).
4. **Confirm with organizers** whether cross-record 30-min overlap pairing is allowed in validation/test before ever deploying any paired model.
