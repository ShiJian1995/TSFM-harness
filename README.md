# TSFM-Harness: A Decoupled Operational Framework for Frozen Time Series Foundation Models

Official reference implementation and reproducibility package for **"TSFM-Harness: A Decoupled Operational Framework for Frozen Time Series Foundation Models"** (*IEEE Transactions on Industrial Informatics*, under double-blind review).

> **Double-Blind Review Notice:** This repository is kept private during peer review and will be made public upon acceptance.

## Table of Contents

- [1. What Is TSFM-Harness?](#1-what-is-tsfm-harness)
- [2. Choose Your Reproduction Track](#2-choose-your-reproduction-track)
- [3. Track A: Fast CPU Reproduction (< 10 Seconds)](#3-track-a-fast-cpu-reproduction--10-seconds)
- [4. Track B: Full GPU Reproduction from Scratch](#4-track-b-full-gpu-reproduction-from-scratch)
  - [Step 1: Prepare Datasets](#step-1-prepare-datasets)
  - [Step 2: Install Frozen TSFM Backbones](#step-2-install-frozen-tsfm-backbones)
  - [Step 3: Install & Deploy Laya (421M Decision Model)](#step-3-install--deploy-laya-421m-decision-model)
  - [Step 4: Fast 6-Domain Smoke Test](#step-4-fast-6-domain-smoke-test)
  - [Step 5: Run Full Ordered Experiment Pipeline (RQ1–RQ4)](#step-5-run-full-ordered-experiment-pipeline-rq1rq4)
- [5. Headline Benchmark Results](#5-headline-benchmark-results)
- [6. Repository Structure](#6-repository-structure)
- [7. Extending to New Domains or New Frozen TSFMs](#7-extending-to-new-domains-or-new-frozen-tsfms)
- [8. Troubleshooting & FAQ](#8-troubleshooting--faq)
- [9. License](#9-license)

---

## 1. What Is TSFM-Harness?

Pretrained Time Series Foundation Models (TSFMs)—such as **Chronos-2**, **TimesFM-3.0**, and **Chronos-Bolt**—can forecast many industrial assets from a single frozen checkpoint without per-site training. In real industrial deployments, however, direct zero-shot inference often degrades due to **sensor faults**, **noisy exogenous covariates**, **physical output limits** (e.g., solar power cannot be negative and is zero at night), **delayed measurement feedback**, and **seasonal distribution shifts**.

**TSFM-Harness** wraps *any* frozen TSFM as a **black-box probabilistic forecaster** (zero weight updates, zero internal feature hooks, zero multi-TSFM ensembling) using **four modular operational pillars**:

![TSFM-Harness Four-Pillar Operational Architecture](assets/fig1_architecture.png)

| System Pillar | Problem Solved | What It Does | Core Code |
| :--- | :--- | :--- | :--- |
| **1. Declarative Domain Interface** | Per-site engineering breaks scalability across heterogeneous assets | Declares physical bounds, spatial neighbors, legal fault rules, and feature transforms in JSON—zero runtime code edits needed for new domains | `ontologies/*.json`, `chrono_harness/fook_ontology.py`, `chrono_harness/business_layer.py` |
| **2. Context Engineering (Stage 1)** | Sensor spikes/flatlines/drifts and noisy covariates corrupt frozen inference | Runs 3-tier fault handling (`clean` re-inference, `shield`, `pass`) and linear-complexity bidirectional covariate selection scored directly on frozen-model error | `chrono_harness/diagnostics_library.py`, `chrono_harness/tsfm_forward_selector.py` |
| **3. Guarded Auxiliary Tools & Verification (Stage 2)** | Online residuals can overfit stationary streams; physical clamping distorts interval coverage | Combines analog retrieval and an online $L_1$ residual expert under error-excess & zero-weight pass-through gates, followed by pluggable active-hour conformal calibration (`TailACI` / `Additive ACI` / `AgACI`) | `chrono_harness/phase5_chronos2_harness.py`, `chrono_harness/sandbox_and_gate.py` |
| **4. Closed-Loop Policy Control (Stage 3)** | Static fusion rules cannot adapt across time-of-day regimes or seasonal shifts | Uses a lightweight 71K adapter on frozen 421M `Laya` to dynamically blend 8 candidate forecast combinations across four 6-hour blocks with replay, validation rollback, and delayed Hedge mixing (or runs a `1.08 GB` **Deterministic Edge Mode** without Laya) | `chrono_harness/plane_c_laya_v2.py` |

---

## 2. Choose Your Reproduction Track

| Track | Hardware Needed | Runtime | What You Can Reproduce |
| :--- | :--- | :--- | :--- |
| **Track A: Fast CPU Verification** | Any CPU (no GPU, no dataset downloads) | `< 10 s` | All unit tests, **Table II**, **Table III (Parts A & B)**, 5-seed stability, Year-2 crossover, unseen non-energy audit, and **Figs. 2–5** from archived `results/*.csv` (`0.8 MB`) |
| **Track B: Full GPU End-to-End Run** | 1× NVIDIA GPU (≥ 4 GB VRAM; live harness peak is `1.08–2.07 GB`) | Minutes (`--fast-6`) to hours (full 22+3+4 benchmarks) | Re-run every frozen backbone, external baseline, deep baseline, ablation, LoRA comparison, and VRAM/latency benchmark from raw data |

---

## 3. Track A: Fast CPU Reproduction (< 10 Seconds)

Use this track to verify code integrity and reproduce every paper table, statistical test, and figure immediately on any laptop.

### 3.1 Clone and Install Core CPU Dependencies

```bash
git clone https://github.com/ShiJian1995/TSFM-harness.git
cd TSFM-harness

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 3.2 Run the Unit Test Suite

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

> **Note:** On a CPU-only machine without optional raw OPSD/ETTm2 files or `laya`, `test_causal_invariants.py` automatically skips with an explanatory message, and `test_laya_and_tsfm_api_smoke.py` requires `torch` + `laya`. To run strictly self-contained CPU unit tests without installing GPU packages:
> ```bash
> python -m unittest tests/test_two_layer_architecture.py tests/test_fook_and_l1_cleaning.py tests/test_tsfm_forward_selector.py tests/test_sandbox_and_gate.py tests/test_phase5_chronos2_harness.py -v
> ```

### 3.3 Reproduce All Paper Tables, Statistical Tests, and Figures

All 21 aggregated CSV outputs used in the paper are stored in `results/` (`804 KB` total):

```bash
# 1. Print Table II (with Friedman chi2 & Holm-Bonferroni Wilcoxon p-values),
#    Table III (Parts A & B), 5-seed Stage-3 stability, Year-2 crossover, and Held-Out Non-Energy audit
python scripts/reproduce_tables.py

# 2. Regenerate publication-grade vector PDFs and 300-DPI PNGs of Figs. 2–5 into figures/
python scripts/reproduce_figures.py
```

**Expected outputs:**
- Console prints exact paper metrics (`TSFM-Harness (Laya)` Mean MASE `0.943`, Gain `+4.650%`, active-hour `CovGap80 = 0.006`, Friedman $\chi^2 = 353.30$, Holm $p \le 1.39 \times 10^{-3}$; Fault Stress `+14.88%`; 5-seed `+4.6236% ± 0.0056%`; Year-2 `0.712 / +5.590%`).
- `figures/` contains `fig2_critical_difference_and_ranks.{pdf,png}`, `fig3_domain_breakdown_and_cross_backbone.{pdf,png}`, `fig4_ablation_and_calibration.{pdf,png}`, and `fig5_year2_datarich_and_evolution.{pdf,png}`.

---

## 4. Track B: Full GPU Reproduction from Scratch

All GPU experiments were verified on **Python 3.10 + PyTorch 2.5.1 (CUDA 12.4)** on a single NVIDIA RTX 4060 Ti (16 GB). Follow Steps 1–5 in order.

### Step 1: Prepare Datasets

All benchmarks follow the strictly causal day-ahead contract in [`protocol.json`](protocol.json): forecast horizon $H = 24\text{ h}$, observation latency $\Delta = 27\text{ h}$ (ground truth matures after $L_{\text{mat}} = 3$ days), 7-day cold start, and zero cross-dataset state transfer.

| Benchmark Group | Series Count | Source | How Obtained |
| :--- | :---: | :--- | :--- |
| **Solar, Wind, Dist. Load (Liander)** | 9 | [`OpenSTEF/liander2024-energy-forecasting-benchmark`](https://huggingface.co/datasets/OpenSTEF/liander2024-energy-forecasting-benchmark) | **Auto-downloaded** from Hugging Face on first run |
| **FEV Solar, GEFCom14, EPF DE/BE/FR/NP, ETTh1/ETTh2** | 8 | [`autogluon/fev_datasets`](https://huggingface.co/datasets/autogluon/fev_datasets) | **Auto-downloaded** from Hugging Face on first run |
| **Unseen Non-Energy Audit (Traffic, Speed, Air Quality, Weather)** | 4 | [`autogluon/fev_datasets`](https://huggingface.co/datasets/autogluon/fev_datasets) | **Auto-downloaded** from Hugging Face on first run |
| **National Grid Load (OPSD DE/ES/FR/NL/SE)** | 5 | [Open Power System Data 2020-10-06](https://data.open-power-system-data.org/time_series/2020-10-06) | **Manual download** (`time_series_60min_singleindex.csv`) |
| **ETTm2 (23-series sensitivity check only)** | 1 | [ETDataset (`ETT-small/ETTm2.csv`)](https://github.com/zhouhaoyi/ETDataset) | **Manual download** (`ETTm2.csv`) |
| **Causal Fault Stress Tests (Drift, Freeze, Spike)** | 3 | Derived deterministically from DE-Load, Wind-Opmeer, Solar-Westwoud | **Auto-generated** inside `tsfm_eval/` |

Place the two manually downloaded CSVs under `data/raw/`:

```text
TSFM-Harness/
└── data/
    └── raw/
        ├── time_series_60min_singleindex.csv   # OPSD 2020-10-06 hourly file
        └── ETT-small/
            └── ETTm2.csv                       # Optional sensitivity audit file
```

Alternatively, point to existing copies anywhere on disk via environment variables:

```bash
# Linux / macOS
export OPSD_CSV_PATH=/path/to/time_series_60min_singleindex.csv
export ETTM2_CSV_PATH=/path/to/ETTm2.csv

# Windows PowerShell
$env:OPSD_CSV_PATH = "D:\datasets\time_series_60min_singleindex.csv"
$env:ETTM2_CSV_PATH = "D:\datasets\ETTm2.csv"
```

---

### Step 2: Install Frozen TSFM Backbones

Install CUDA-matched PyTorch, Hugging Face libraries, and the frozen TSFM packages:

```bash
# 1. PyTorch with CUDA (adjust cu124 to match your CUDA driver)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# 2. Shared Hugging Face dependencies
pip install transformers==4.57.6 huggingface-hub>=0.30 accelerate>=1.0 safetensors>=0.4 einops>=0.8

# 3. Primary & cross-backbone frozen TSFMs
pip install chronos-forecasting==2.2.2 timesfm==3.0.2

# 4. Optional: only needed for LoRA comparison (scripts/run_lora_comparison.py)
pip install peft>=0.14
```

| Backbone | Role in Paper | Package (Verified) | Hugging Face Model ID | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Chronos-2** | Primary covariate-aware backbone | `chronos-forecasting==2.2.2` | `amazon/chronos-2` | Supports past + known-future covariates (`1.08 GB` VRAM) |
| **Chronos-Bolt Base** | Cross-backbone & Tier-3 baseline | `chronos-forecasting==2.2.2` | `amazon/chronos-bolt-base` | Univariate, loaded in `bfloat16` |
| **TimesFM-3.0 (330M)** | Cross-backbone & Tier-3 baseline | `timesfm==3.0.2` | `google/timesfm-3.0-pytorch` | Exposes `from timesfm3 import TimesFM3Forecaster` |
| **TimesFM-2.5 (200M)** | Optional Tier-3 baseline | Source (`TIMESFM_SRC`) | `google/timesfm-2.5-200m-pytorch` | Clone [google-research/timesfm](https://github.com/google-research/timesfm) and set `TIMESFM_SRC=/path/to/timesfm/src` |
| **Sundial (128M)** | Optional Tier-3 baseline | `transformers==4.57.6` | `thuml/sundial-base-128m` | Loaded via `AutoModelForCausalLM(..., trust_remote_code=True)` |

**Optional pre-download & smoke check** (models otherwise download automatically on first run):

```bash
# Optional mirror for restricted networks:
# export HF_ENDPOINT=https://hf-mirror.com

huggingface-cli download amazon/chronos-2
huggingface-cli download amazon/chronos-bolt-base
huggingface-cli download google/timesfm-3.0-pytorch

python -c "from chronos import Chronos2Pipeline; Chronos2Pipeline.from_pretrained('amazon/chronos-2', device_map='cuda'); print('Chronos-2 OK')"
```

---

### Step 3: Install & Deploy Laya (421M Decision Model)

Stage 3 uses the frozen pretrained 421M decision model [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya) (395M ModernBERT-large encoder + 2-layer Transformer decision head, Apache-2.0) paired with our zero-initialized 71K-parameter continual bottleneck adapter (`chrono_harness/plane_c_laya_v2.py`).

```bash
pip install laya==0.5.6

# Optional: pre-download to default HF cache or a standalone offline folder
huggingface-cli download convaiinnovations/laya
# For air-gapped production servers:
huggingface-cli download convaiinnovations/laya --local-dir ./models/laya
```

> **Critical Flag (`vegaml=False`):** Always load Laya with `vegaml=False` (already enforced inside `LayaContinualControllerV2` and `LayaDecisionAdapter`) so it loads the **421M ModernBERT-large** model rather than the 0.8B VegaAgent default.

Choose one of three deployment modes depending on your hardware and network policy:

| Mode | Peak VRAM | Daily Latency (RTX 4060 Ti) | Requires Laya? | When to Use |
| :--- | :---: | :---: | :---: | :--- |
| **Mode A: Full Stage 3 (Online / Cached GPU)** | `2.07 GB` | `128.7 ms/day` (+`123.7 ms` weekly update) | Yes | Highest accuracy (`+4.65%` clean, `+5.59%` Year-2) and cross-domain LODO warm-start |
| **Mode B: Air-Gapped / Offline Production** | `2.07 GB` | `128.7 ms/day` | Local folder (`LAYA_MODEL_PATH`) | Industrial intranet servers with zero external internet access |
| **Mode C: Deterministic Edge Mode (`Det`)** | `1.08 GB` | `51.1 ms/day` | **No** | Sub-2 GB edge GPUs (`+4.08%`, retaining 88% of full Laya gain without installing `laya`) |

**Verify Mode A (Standard GPU):**

```python
from chrono_harness.plane_c_laya_v2 import LayaContinualControllerV2

ctrl = LayaContinualControllerV2(
    model_id="convaiinnovations/laya",  # auto-uses local HF cache if present
    device="cuda",                      # falls back to "cpu" if CUDA unavailable
    bottleneck_dim=32,                  # 70,917 trainable adapter parameters
    rlcd_weight=0.05,
    k_update=7,
)
print(f"Laya OK | d_model={ctrl.d_model} | adapter_params={ctrl.count_continual_params()}")
```

**Configure Mode B (Offline / Air-Gapped Server):**

```bash
# Linux / macOS
export LAYA_MODEL_PATH=/opt/models/laya
export HF_HUB_OFFLINE=1

# Windows PowerShell
$env:LAYA_MODEL_PATH = "C:\models\laya"
$env:HF_HUB_OFFLINE = "1"
```

**Configure Mode C (Deterministic Edge Mode — No Laya Needed):**

```python
from chrono_harness.phase5_chronos2_harness import Phase5Chronos2Harness

harness_edge = Phase5Chronos2Harness(
    profile=domain_profile,
    use_laya=False,  # runs Stage 1 + Stage 2 deterministic anchor + TailACI (1.08 GB VRAM)
)
```

---

### Step 4: Fast 6-Domain Smoke Test

Before launching the full 22-benchmark suite, run the built-in `--fast-6` mode to verify your end-to-end GPU stack on 6 representative domains in a few minutes:

```bash
python scripts/run_main_harness.py --fast-6
python scripts/run_baselines.py --fast-6
python scripts/run_deep_baselines.py --fast-6
```

---

### Step 5: Run Full Ordered Experiment Pipeline (RQ1–RQ4)

Run the core pipeline in order (**Steps 5.1 → 5.3** build the shared master leaderboard and caches; **Steps 5.4–5.5** can then run independently):

```bash
# --- Core Pipeline (run in order) ---
# 5.1 Main TSFM-Harness & stage ablations -> results/phase5_chronos2_26ds_eval.csv (Table III)
python scripts/run_main_harness.py

# 5.2 External Tier 1 / 3 / 4 baselines & wrappers -> results/ieee_tii_step1_26ds_comparison.csv
python scripts/run_baselines.py

# 5.3 Online deep forecasters & unified 22-method leaderboard -> results/ieee_tii_master_26ds_19methods.csv (Table II, Fig. 2, Fig. 3 left)
python scripts/run_deep_baselines.py

# --- Stage 3 Dissection, Non-Contextual Controls, LODO & 5-Seed Audit (RQ2) ---
# 5.4 Dump causal traces -> results/traces_v2/
python scripts/run_stage3_traces.py
# Run RLCD, guard, non-contextual mirror-descent, and LODO ablations -> results/pilot_plane_c_laya_v2_final.csv (Fig. 4 left)
python scripts/run_stage3_ablation.py --ablations --lodo
# Run 5-seed stability audit (seeds 42–46) -> results/ieee_tii_plane_c_multiseed_clean22.csv
python scripts/run_stage3_multiseed.py

# --- Additional RQ2–RQ4 Experiments (run in any order after 5.1) ---
python scripts/run_same_pipeline_cal.py      # Same-pipeline TailACI vs. Add. ACI / AgACI -> ieee_tii_same_pipeline_cal_ablation.csv
python scripts/run_year2_datarich.py         # Year-2 crossover & Q1–Q8 evolution (Fig. 5) -> ieee_tii_year2_datarich_15ds.csv
python scripts/run_lora_comparison.py        # Chronos-2 + LoRA vs. TSFM-Harness (run after Year-2) -> ieee_tii_gap2_lora_vs_harness_4ds.csv
python scripts/run_cross_backbone.py         # Chronos-2 / TimesFM-3.0 / Chronos-Bolt portability (Fig. 3 right) -> ieee_tii_cross_backbone_6ds.csv
python scripts/run_sensitivity.py            # Hyperparameter sweeps -> ieee_tii_gap1_sensitivity_6ds.csv
python scripts/run_delay_horizon.py          # 0/12/27h delay & sub-horizon slices -> ieee_tii_gap3_*.csv
python scripts/run_heldout_nonenergy.py      # 4 unseen non-energy benchmarks (JSON onboarding) -> ieee_tii_heldout_nonenergy_eval.csv
python scripts/run_efficiency_profile.py     # Isolated-process GPU VRAM & latency -> ieee_tii_real_efficiency_measured.csv

# --- Rebuild All Paper Tables & Figures ---
python scripts/reproduce_tables.py
python scripts/reproduce_figures.py
```

---

## 5. Headline Benchmark Results

Summary across the **22 distinct clean hourly benchmarks** under $\Delta = 27\text{ h}$ observation latency ($L_{\text{mat}} = 3$ days) and 7-day cold starts:

| Method | Mean MASE ↓ | Gain vs. Chronos-2 ↑ | CRPS ↓ | Active $\text{CovGap}_{80}$ ↓ | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Chronos-2 Base (Single Frozen) | 0.980 | +0.000% | 0.768 | 0.046 | 1.08 GB |
| C2 + Additive ACI | 0.980 | +0.000% | 0.768 | **0.006** | 1.08 GB |
| C2 + ELF (Online Linear) | 0.981 | −0.252% | 0.769 | 0.048 | 1.08 GB |
| C2 + DeltaAdapter | 0.987 | −0.836% | 0.775 | **0.006** | 1.08 GB |
| TSFM-Harness (Deterministic Mode) | 0.949 | +4.077% | 0.749 | 0.007 | 1.08 GB |
| TSFM-Harness (Unhedged Laya) | **0.943** | +4.523% | **0.744** | **0.006** | 2.07 GB |
| **TSFM-Harness (Full Stage 3)** | **0.943** | **+4.650%** | **0.744** | **0.006** | 2.07 GB |

- **Statistical Significance:** Outperforms all 17 external baselines, Deterministic Mode ($p_{\text{Holm}} = 1.39 \times 10^{-3}$), and Frozen Laya ($p_{\text{Holm}} = 6.39 \times 10^{-4}$).
- **Sensor-Fault Stress Tests (3 Series):** Cuts MASE from `1.416` to `1.181` (**+14.88%** gain; ablating sanitization on Deterministic Mode drops gain from `+14.62%` to `+11.48%`).
- **Year-2 Resilience (13 Two-Year Series):** Achieves MASE `0.712` (`+5.59%`), beating offline Year-1-trained DLinear, PatchTST, iTransformer, and TiDE across every clean domain ($p_{\text{Holm}} \le 0.0139$).
- **Cross-Backbone Portability (5 Clean Domains, Zero Ensembling):** `+6.62%` on Chronos-2, `+23.34%` on TimesFM-3.0, and `+26.13%` on Chronos-Bolt.

---

## 6. Repository Structure

```text
TSFM-Harness/
├── chrono_harness/                 # Core 4-pillar operational framework package
│   ├── fook_ontology.py            # Pillar 1: Declarative ontology loader O=(P,G,R,M)
│   ├── business_layer.py           # Pillar 1: Declarative physical transforms & JSON compiler
│   ├── diagnostics_library.py      # Pillar 2: Stage 1 fault probes & statistical detectors
│   ├── feature_library.py          # Pillar 2: Exogenous feature & calendar harmonic builders
│   ├── tsfm_forward_selector.py    # Pillar 2: Stage 1 O(K) bidirectional covariate selector
│   ├── sandbox_and_gate.py         # Pillar 3: Stage 2 risk monitor (R_t) & zero-weight gates
│   ├── phase5_chronos2_harness.py  # Pillars 2–3: Daily causal loop & TailACI calibrator
│   ├── plane_c_laya_v2.py          # Pillar 4: Stage 3 Laya adapter, replay, OOS rollback, Hedge
│   └── deep_baselines.py           # Online & Year-1 deep baselines (DLinear, PatchTST, iTransformer, TiDE)
├── ontologies/                     # Declarative JSON domain configs + onboarding guide
├── tsfm_eval/                      # Causal data loaders, black-box TSFM runners, wrapper baselines & metrics
├── scripts/                        # CPU table/figure verification + ordered RQ1–RQ4 experiment runners
├── results/                        # Lightweight archived paper summary CSVs (21 files, 0.8 MB)
├── tests/                          # Unit test suite (causal invariants, gates, ontology, harness)
├── assets/fig1_architecture.png    # Architecture schematic
├── protocol.json                   # Strict causal operational contract
├── requirements.txt                # CPU core + verified GPU dependency specs
├── pyproject.toml                  # Python package metadata
└── LICENSE                         # Apache-2.0
```

---

## 7. Extending to New Domains or New Frozen TSFMs

- **Onboard a new domain without editing runtime code:** Copy any JSON file in `ontologies/`, specify physical bounds ($\mathcal{P}$), neighbor list ($\mathcal{G}$), legal fault actions ($\mathcal{R}$), and analog similarity axes ($\mathcal{M}$), and load it via `chrono_harness.business_layer`. See [`ontologies/README.md`](ontologies/README.md) and `scripts/run_heldout_nonenergy.py` for a full worked example.
- **Swap in a new frozen TSFM backbone:** Add one black-box wrapper in `tsfm_eval/tsfm_runner.py` accepting causal contexts (and optional covariates) and returning `(N, H)` point forecasts plus `(N, 9, H)` predictive quantiles ($q_{0.1}\text{--}q_{0.9}$). No downstream Stage 1–3 code needs modification.

---

## 8. Troubleshooting & FAQ

- **`FileNotFoundError: OPSD CSV not found` when running GPU scripts or `test_causal_invariants.py`:** Download `time_series_60min_singleindex.csv` (OPSD 2020-10-06) into `data/raw/` or export `OPSD_CSV_PATH` (see [Step 1](#step-1-prepare-datasets)). Note that Track A (`reproduce_tables.py` and `reproduce_figures.py`) does **not** require raw OPSD downloads.
- **`ImportError` reading `.parquet` datasets from Hugging Face:** Ensure `pyarrow>=14.0` is installed (`pip install pyarrow`).
- **Slow or blocked Hugging Face downloads:** Set `HF_ENDPOINT=https://hf-mirror.com` before running `huggingface-cli download` or scripts, or pre-download checkpoints once and set `HF_HUB_OFFLINE=1` + `LAYA_MODEL_PATH`.
- **Unexpected 0.8B model download in Laya:** Make sure `vegaml=False` is passed to `laya.agent.Agent(...)` (handled automatically by `LayaContinualControllerV2` and `LayaDecisionAdapter`).
- **Running on a sub-2 GB GPU or without `laya`:** Use Deterministic Edge Mode (`use_laya=False`), which requires only `1.08 GB` VRAM (`51.1 ms/day`) and achieves `+4.08%` gain without installing `laya`.

---

## 9. License

Released under the [Apache License 2.0](LICENSE).
