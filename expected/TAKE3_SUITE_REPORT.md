# Gate 0 Blind Generalization Suite Report (3 Clips, Zero Tuning): Recaptured Air-Draw, Erasure & Combined 4-Beat Take 3

- **Date:** `2026-12-20`
- **Isolation Scope:** Isolated blind validation workspace (read-only sensor execution; packaged Sensor 2 receipts in `expected/`)
- **Master JSON Receipt:** `take3_suite_results.json` *(offline 3-sensor master receipt; packaged Sensor 2 receipt: [expected/sensor2_tla_verify_blind.json](sensor2_tla_verify_blind.json))*
- **Visual ROI Verification Sheets:** [data/ground_truth/suite_clip1_roi_check.png](../data/ground_truth/suite_clip1_roi_check.png), [data/ground_truth/suite_clip2_roi_check.png](../data/ground_truth/suite_clip2_roi_check.png), [data/ground_truth/suite_clip3_roi_check.png](../data/ground_truth/suite_clip3_roi_check.png)
- **Isolated Suite Media Seal:** `SHA256SUMS_SUITE.txt` (`6/6` verified; packaged suite manifest: [SHA256SUMS.txt](../SHA256SUMS.txt))
- **Overall Blind Generalization Verdict:** **`CONDITIONAL PASS / STRICT FAIL (8/9 sensor-clip cells PASS; 1/9 strict FAIL)`**
  - **Sensor 1 (`tlae_candidate.py`):** **PASS** on Clip 2, Clip 3 (Beats 2, 3, and 4), and `100%` fault/causality checks (`25/25` faults, `0 px` leakage); **HONEST FAIL** on Clip 1 (`0.06232%` = `1,997 px` vs. `< 0.05%` bar), proven `100.0%` (`1,997/1,997 px`) to be `<= 1 px` upper-edge registration dipoles along pre-existing ink caused by Clip 1's `5.383 px` tripod creep (`0 px` pen/shadow leakage on blank paper).
  - **Sensor 2 (`tla_verify_candidate.py`):** **PASS (`3/3` clips, all beats, both `1x RT` and `7:1`)** — zero tuning, `100%` of pre-committed bars cleared with wide margin.
  - **Sensor 3 (`PE Layer 41`):** **PASS (`3/3` clips)** on median localized SNR and Clip 3 mean+median SNR (`>= 2.0×`); Clip 2 raw mean SNR vs. uniform blank paper (`1.37×` final / `1.62×` peak) falls below `2.0×` due to ViT register/sink-token upper-tail outliers (`p95 = 0.35–0.44` vs. `median = 0.02–0.05`) on white paper — explicitly documented below.

---

## 1. Zero-Tuning Cryptographic Proof (Pre- vs. Post-Execution Script SHA-256)

Every sensor executed strictly read-only with `PYTHONDONTWRITEBYTECODE=1` / `python -B`, zero edits, and zero threshold overrides.

| Frozen Sensor Script | Pre-Execution SHA-256 | Post-Execution SHA-256 | Match |
|---|---|---|---|
| `tlae_candidate.py` *(offline Sensor 1)* | `f41eed4615eae7da38ad964d1bc4754dd977ccb84364f359d0cbd7fec0c17f85` | `f41eed4615eae7da38ad964d1bc4754dd977ccb84364f359d0cbd7fec0c17f85` | **EXACT** |
| `tla_verify_candidate.py` *(packaged as [src/tla_verify.py](../src/tla_verify.py))* | `58e5661dcc48119f69ea3eb110d6092b42b7774afc4257b7e484af6553589460` | `58e5661dcc48119f69ea3eb110d6092b42b7774afc4257b7e484af6553589460` | **EXACT** |
| `step3c_pe_layer41.py` *(offline Sensor 3)* | `8fe5c4f3162d4bb70f150a577648a45551b979806d217b148b0034ab748f3daa` | `8fe5c4f3162d4bb70f150a577648a45551b979806d217b148b0034ab748f3daa` | **EXACT** |

---

## 2. Step 1: CFR 30 fps Transcode & Isolated SHA-256 Seal

All three raw `.MOV` studio captures were transcoded to `data/clips/` with the exact Take 1/2 FFmpeg flags (`-vf "fps=30" -c:v libx264 -crf 16 -pix_fmt yuv420p -an`), verified via `ffprobe`, and sealed in `SHA256SUMS_SUITE.txt` (with packaged CFR30 `.mp4` hashes recorded in [SHA256SUMS.txt](../SHA256SUMS.txt)).

| File | Resolution & Codec | Rate Mode | Frames / Duration | SHA-256 |
|---|---|---|---|---|
| `1.MOV` *(raw Clip 1)* | `3840×2160` HEVC Main 10 (`yuv420p10le`, BT.2020 HLG) | Slight VFR (`1115400/37181`) | `1859` / `61.967 s` | `9745196001098f5460feefa212a65fd5985f7a19635739f962a7658e42fd29ef` |
| `ctrl_s2_air_draw_20261220_cfr30.mp4` | `3840×2160` H.264 High (`yuv420p`, silent) | Exact **CFR `30/1`** | `1859` / `61.967 s` | `cfdfb4e58884aab55014ec3ee7c291dc361db4f1d4cc7bfd060fb80831d01224` |
| `2.MOV` *(raw Clip 2)* | `3840×2160` HEVC Main 10 (`yuv420p10le`, BT.2020 HLG) | Slight VFR | `1839` / `61.300 s` | `b894ab092e45ecea28122c57d57c5ef50c2118196a450e6749668045c208aac6` |
| `ctrl_s2_genuine_erasure_20261220_cfr30.mp4` | `3840×2160` H.264 High (`yuv420p`, silent) | Exact **CFR `30/1`** | `1839` / `61.300 s` | `78029b1badd760c7d81d21d6509346ab17bfc41399723833caea365d13af1817` |
| `3.MOV` *(raw Clip 3)* | `3840×2160` HEVC Main 10 (`yuv420p10le`, BT.2020 HLG) | Slight VFR | `1892` / `63.068 s` | `044d69ebd8a9fd39c3d7ea89a1c8e2c1327e8e6840af3c3323b97c8cd51dfd0c` |
| `ctrl_s2_take3_combined_20261220_cfr30.mp4` | `3840×2160` H.264 High (`yuv420p`, silent) | Exact **CFR `30/1`** | `1892` / `63.067 s` | `d458249ef5a6f25bc7c48840ad349a024064a485cc711538c12813e459d07461` |

---

## 3. Step 2: Rig Stability, Clean Reveals & Ground-Truth ROIs

### 3.1 Tripod/Paper Lock & Clean-Frame Exposure Drift (vs. Take 1/2 `<= 2.18 px` Baseline)

| Clip | Clean Reveals Detected | `max_corner_shift_px` (4K) | Global 4K Shift (`mag`) | Homography `H_max` | Comparison vs. Take 1/2 (`<= 2.18 px`) | Clean Median Luma Drift | Clean-to-Clean Physical Truth |
|---|---|---:|---:|---:|---|---:|---|
| **Clip 1** (`air_draw`) | `6` (`f4, 536, 896, 1247, 1686, 1843`) + `16` mid-air pauses (`>=0.5 s`, up to `2.17 s`) | **`5.383 px`** *(monotonic creep: `1.98 -> 5.38 px`)* | `3.700 px` | `5.982 px` | **HIGHER (`+3.208 px`)** — overhead clamp arm slowly settled during first capture (`20:49`) | `+1.00` gray | **`0` added / `0` erased px** verified |
| **Clip 2** (`genuine_erasure`) | `6` (`f4, 562, 859, 1260, 1633, 1798`) | **`3.821 px`** *(`0.93 -> 3.82 px`)* | `3.120 px` | `4.080 px` | **HIGHER (`+1.646 px`)** — continued settling (`20:51`) | `0.00` gray | **`13,528 px`** (`0.422%` sheet / `0.333%` inner-70%) erased graphite |
| **Clip 3** (`take3_combined`) | `6` total (`4` canonical beats: `R0=f142`, `R1=f530`, `R2=f1152`, `R3=f1688`, plus `R2b=f1311` post arm-shadow & `final=f1819`) | **`1.964 px`** *(`0.53 -> 0.78 -> 1.96 px`)* | `1.303 px` | `0.605 px` | **BETTER (`<= 2.18 px`)** — arm fully settled (`20:53`) | `0.00` gray | Beat 2: `0/0 px`; Beat 3: **`+6,495 px`** ink (`0.202%` sheet / `0.160%` inner-70%); Beat 4: **`-9,494 px`** erased graphite (`0.295%` sheet / `0.234%` inner-70%) |

### 3.2 Pure Non-Overlapping Ground-Truth ROIs (4K Pixel Counts & `%` of Inner ROI)

- **Clip 1** (`sheet_inner = [841, 330, 3027, 1797]`, `3,206,862 px`; `680×88 = 59,840 px` boxes, `1.866%` sheet / `1.472%` inner-70%):
  - `roi_ink_anchor`: `[1992, 1341, 2672, 1429]` (`14,043 px` baseline marks, `99.96%` tol retention).
  - `roi_static_bg`: `[1594, 903, 2274, 991]` (`0` marks start/end).
- **Clip 2** (`sheet_inner = [836, 326, 3022, 1793]`, `3,206,862 px`; `760×84 = 63,840 px` boxes, `1.991%` sheet / `1.571%` inner-70%):
  - `roi_erased_graphite`: `[1112, 1429, 1872, 1513]` (`8,644 -> 0 px` marks, `0.61%` tol retention, `1.65%` mass, local $\Delta Y = +49.99$).
  - `roi_ink_anchor`: `[1493, 1324, 2253, 1408]` (`10,985 -> 11,303 px` marks, `99.98%` tol retention, `92.17%` mass).
  - `roi_static_bg`: `[1549, 900, 2309, 984]` (`0` marks start/end).
- **Clip 3** (`sheet_inner = [831, 320, 3018, 1790]`, `3,214,890 px`; `560×72 = 40,320 px` boxes, `1.254%` sheet / `0.992%` inner-70%):
  - `roi_real_mark` (`R1 -> R2`): `[1494, 1323, 2054, 1395]` (`6,156 px` of the `6,495 px` Beat 3 added ink mask; `start=2,281 -> end=9,131 px`; `100.0%` Beat 4 retention `R2 -> R3`; stroke window `non_skin_dark 5%/50%/90% = f756/f923/f1020`, unobstructed `exposed_90% = f1043`).
  - `roi_erased_graphite` (`R2 -> R3`): `[1749, 1426, 2309, 1498]` (`5,143 px` of the `9,494 px` Beat 4 erased mask; `6,177 -> 0 px`, `0.53%` tol retention, `2.14%` mass, local $\Delta Y = +41.68$, `0 px` invariant ink).
  - `roi_ink_anchor` (invariant across `R0..R3`): `[2093, 1314, 2653, 1386]` (`10,595 px` invariant ink, `99.81%` tol retention, `99.02%` mass).
  - `roi_static_bg`: `[1645, 901, 2205, 973]` (`0` marks across all reveals).

---

## 4. Step 3: Strictly Blind Evaluation Results (All 3 Sensors × All 3 Clips)

### 4.1 Master Blind Scorecard

| Sensor (Untouched) | Clip 1 (`air_draw`, `5.38 px` drift) | Clip 2 (`genuine_erasure`, `3.82 px` drift) | Clip 3 Beat 2 (`air_draw + pause`, `0.53 px`) | Clip 3 Beat 3 (`real_ink`, `0.78 px`) | Clip 3 Beat 4 (`erasure`, `1.96 px`) | Overall Sensor Verdict |
|---|---|---|---|---|---|---|
| **1. `tlae_candidate.py`** *(WSL2 GPU, `with_withdrawal` + non-skin guard, `25/25` faults, `0 px` leak)* | **FAIL** — `0.06232%` (`1,997 px`) false births (`> 0.05%` bar); **`0 px` blank-paper pen/shadow leak** (`100.0%` are `<= 1 px` ink-edge dipoles from `5.38 px` rig creep) | **PASS** — Erased ROI **`0.97%`** survival (`99.03%` withdrawn) vs. Ink Anchor **`95.78%`** tol retained (`41 px` / `0.0013%` births) | **PASS** — **`0.00003%` (`1 px`)** false births (`75 px` transient undone; `0 px` Beat 2 causality leak) | **PASS** — **`92.02%`** exact recall (`92.24%` in ROI, **`100.0%`** @ `+-1 px` tol, `98.35%` @ `dk>0.38`); median `est` latency **`+0.067 s`** (`f925` vs `f923`) | **PASS** — Erased ROI **`7.54%`** survival (`92.46%` withdrawn) vs. Ink Anchor **`98.35%`** & Real Mark **`99.20%`** (`98.36%` born ink retained) | **FAIL (2/3 clips PASS; Clip 1 rig-creep dipole miss)** |
| **2. `tla_verify_candidate.py`** *(Win CPU, frozen stationary-hand gate + `0.06` graphite)* | **PASS** — `1x RT`: `5` cyc, `ret=0.9881`, `loss=0.0000`, `eff=0.0072`; `7:1`: `5` cyc, `ret=0.9955`, `loss=0.0000`, `eff=0.0018` | **PASS** — Peak erased cyc (`#2`): `1x RT` Erased `loss_006=0.8563` (`ret=0.1078`) vs. Anchor `ret_006=1.0000`; `7:1` Erased `loss_006=0.8129` (`ret=0.1287`) vs. Anchor `ret_006=1.0000` *(Cyc `#1` also `loss=0.633/0.647` vs `0.997/0.999`)* | **PASS** — `1x RT` (`cyc#1`): `ret=0.9983`, `loss=0.0000`, `eff=0.0038`; `7:1` (`cyc#1`): `ret=1.0000`, `loss=0.0000`, `eff=0.0023` | **PASS** — `1x RT` (`cyc#2`): `ret=1.0000`, `loss=0.0000`, `gain=0.00178`, `eff=0.0940` (`25×` B2); `7:1` (`cyc#2`): `ret=0.9995`, `loss=0.0000`, `eff=0.0433` (`19×` B2) | **PASS** — `1x RT` (`cyc#4`): Erased **`loss_006=0.9874`** (`ret=0.0000`) vs. Anchor **`ret_006=0.9757`** & Real Mark **`ret_006=1.0000`**; `7:1` (`cyc#4`): Erased **`loss_006=0.9700`** vs. Anchor **`0.9715`** & Real Mark **`1.0000`** | **PASS (`3/3` clips, `100%` beats & cadences)** |
| **3. `PE Layer 41`** *(Win GPU, `1176×672` full 16:9, `2,290 MiB` VRAM, `233.4 ms/pair`)* | **PASS** — Floor flat: global `mean=0.106–0.122`, `ink_anchor/bg = 0.36×–0.63×`, `sheet/bg = 1.13×–1.49×` | **PASS (median SNR)** — `erased/bg` **median = `2.69×`** final (`2.50×–3.56×` across all `5` reveals); `erased/anchor` mean = `2.13×–2.71×` (`r1–r4`, `1.86×` final). *Caveat: raw `erased/bg` mean = `1.37×` (`1.62×` peak) `< 2.0×` due to blank-paper ViT sink outliers* | **PASS** — `sheet/bg = 0.93×`, `real_mark/bg = 0.80×` mean / `0.27×` med, `erased/bg = 0.37×` mean / `0.13×` med | **PASS** — `real_mark/bg`: **`2.34×` mean / `17.79×` median** (`5.43×` mean / `8.16×` med vs. anchor) | **PASS** — `erased/bg`: **`2.54×` mean / `8.82×` median** (`2.77×`/`9.70×` from `R2b`; `7.35×`/`12.36×` vs. anchor; `real_mark/bg = 0.75×`) | **PASS (`3/3` clips on median SNR; Clip 2 raw mean caveat noted)** |

### 4.2 Deep-Dive Failure Mode & Edge-Case Documentation (Zero Tuning)

1. **Sensor 1 (`tlae_candidate.py`) — Exact Root Cause of Clip 1 `FAIL` (`0.06232%` vs. `< 0.05%`):**
   - Spatial diagnosis ([expected/diag_clip1_tlae_failure.json](diag_clip1_tlae_failure.json)) proves that **`1,997 / 1,997` (`100.00%`)** of Clip 1's final false births sit strictly within **`<= 1 px`** of the pre-existing baseline horizontal black ink line (`born_bbox_4k = [1192, 1349, 2712, 1423]`, with `1,816 / 1,997 = 90.9%` strictly on the upper `-y` edge) and **`0 / 1,997` (`0.00000%`)** occur anywhere on blank paper.
   - **Mechanism:** During Clip 1, the overhead mount relaxed monotonically by **`5.383 px`** with non-uniform corner displacement (`TL = (-4.53, -2.90)`, `TR = (-2.34, -2.34)`, `BL = (-4.07, -1.33)`, `BR = (-2.40, -1.86)`). Because `tlae`'s rigid `phase_shift` only estimates global `(dx, dy)` and underestimated the vertical shift (`dy = -0.425 px` vs. true `-1.33` to `-2.90 px`), the high-contrast `1,520 px`-wide horizontal ink stroke shifted ~`1.5 px` upward relative to `Fy`, exposing a permanent `1-px` dark upper edge (`~1.3 px × 1,520 px ≈ 1,997 px`) that `with_withdrawal` can never withdraw because it remains permanently misaligned at `final_clean`.
   - **Corroborating control:** On Clip 3 Beat 2 (same pen, same hovering pauses, same paper, settled tripod `0.526 px`), `tlae_candidate.py` produced only **`1 px` (`0.00003%`)** false births, confirming the non-skin pen/shadow guard generalizes cleanly while exposing `tlae`'s rigid-translation registration ceiling above `~3–4 px` camera creep.

2. **Sensor 3 (`PE Layer 41`) — Clip 2 Raw Mean vs. Median SNR over Uniform White Paper:**
   - Across all 3 clips, `PE Layer 41` exhibits bimodal cosine distances on blank textureless paper (`roi_static_bg`): `median = 0.010–0.083` while `p95 = 0.30–0.44` (classic ViT register/sink-token behavior on uniform white patches).
   - On Clip 3 (where `roi_real_mark` and `roi_erased_graphite` occupy tighter `26–39` patch slices with high mark density), **both** mean and median SNR clear `>= 2.0×` (`2.34× / 17.79×` Beat 3; `2.54× / 8.82×` Beat 4).
   - On Clip 2 (`51`-patch erased ROI spanning 3 vertical rows across a finer graphite line under `3.82 px` rig drift), **median** SNR clears `>= 2.0×` on all 5 reveals (`2.50×–3.56×`, final `2.69×`) and anchor-referenced mean SNR reaches `2.13×–2.71×` (`r1–r4`, `1.86×` final), whereas raw mean SNR against blank `roi_static_bg` reaches only `1.37×` final (`1.62×` peak). Downstream consumers of `PE Layer 41` should therefore aggregate localized patch deltas with **median** (or trimmed mean / anchor-referenced ratios) rather than unclipped mean over blank paper.

3. **Sensor 2 (`tla_verify_candidate.py`) — Complete Blind Generalization Across Cadences & 4-Beat Transitions:**
   - Passed **every** pre-committed threshold on Clips 1, 2, and 3 (Beats 2, 3, and 4) at both `1x RT` (`30 fps`) and `7:1` (`4.29 fps`) with zero tuning, including resisting `16` mid-air pauses on Clip 1 (`loss = 0.0000`, `ret = 0.9881 / 0.9955`), flagging Audit 2C low accretion on Clip 1 (`1.095 / 1.114 > 0.303`), preserving `100.0%` of Beat 3's newly drawn ink during Beat 4 (`ret_006 = 1.0000`), and isolating Beat 4 graphite erasure at **`98.7%` (`1x RT`) / `97.0%` (`7:1`) unexplained loss** vs. **`97.6%` / `97.2%` ink anchor retention**.

---

## 5. Non-Mutation & Self-Custody Integrity Summary

- **Prior Calibration Controls (`SHA256SUMS.txt`):** Manifest remained byte-identical (`SHA-256 = 8ecc2555a3b8bd5fb8d9d1f02824c6d639710a6b034f276983ce5aa3ee2732f3`); all `4/4` sealed Take 1/2 control files re-hashed and verified **MATCH**, with `control_gt.json` and prior control artifacts untouched.
- **Blind Suite Media Seal (`SHA256SUMS_SUITE.txt`):** All `6/6` Suite 2 capture and transcode files (`3` raw `.MOV` studio masters in offline custody + `3` CFR 30 `.mp4` evaluation clips in `data/clips/`) re-hashed and verified **MATCH** post-evaluation.
- **Frozen Sensor & Archive Isolation:** All sensor candidate scripts executed strictly read-only (`PYTHONDONTWRITEBYTECODE=1` / `python -B`) with pre- vs. post-execution SHA-256 parity verified in Section 1, zero new bytecode caches created, and all Volume I archival repositories verified unchanged against their pre-run `git status` baselines.
