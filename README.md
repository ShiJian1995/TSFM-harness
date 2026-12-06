# TSFM-Harness: A Decoupled Operational Framework for Frozen Time Series Foundation Models

Official reference implementation and reproducibility package for **"TSFM-Harness: A Decoupled Operational Framework for Frozen Time Series Foundation Models"** (submitted to *IEEE Transactions on Industrial Informatics*).

> **Double-Blind Review Notice:** This repository is maintained in private mode during peer review and will be made public upon acceptance.

---

## Architecture Overview

![TSFM-Harness Four-Pillar Operational Architecture](assets/fig1_architecture.png)

**TSFM-Harness** treats any pretrained Time Series Foundation Model (TSFM) as a **black-box frozen probabilistic forecaster** (zero weight updates, zero internal feature hooks, zero multi-TSFM ensembling), enabling direct deployment across heterogeneous univariate or covariate-aware backbones (`Chronos-2`, `TimesFM-3.0`, `Chronos-Bolt`, etc.).

The framework organizes operational control into **four coupled pillars**:

1. **Declarative Domain Interface (`ontologies/`, `chrono_harness/fook_ontology.py`, `chrono_harness/business_layer.py`)**
   Separates physical output bounds ($\mathcal{P}$), spatial neighbor graphs ($\mathcal{G}$), legal fault-handling rules ($\mathcal{R}$), analog similarity axes ($\mathcal{M}$), and physical feature transforms from the fixed runtime pipeline—enabling code-free onboarding across domains via JSON.
2. **Context Engineering — Stage 1 (`chrono_harness/diagnostics_library.py`, `chrono_harness/tsfm_forward_selector.py`)**
   Combines three-tier staged fault handling (`clean` with $\approx 37\text{ ms}$ sanitized GPU re-inference, `shield`, `pass`) with $O(K)$ error-guided bidirectional covariate selection scored directly against frozen-backbone MAE.
3. **Guarded Auxiliary Tools & Output Verification — Stage 2 (`chrono_harness/phase5_chronos2_harness.py`, `chrono_harness/sandbox_and_gate.py`)**
   Pairs multi-scale analog retrieval (TS-RAG) and an online $L_1$ histogram GBDT residual expert—protected by a multiplicative CUSUM error-excess monitor ($R_t$) and a 28-day zero-weight pass-through gate—with pluggable active-hour bounded conformal calibration (`TailACI` / active-hour `Additive ACI` / `AgACI`).
4. **Closed-Loop Time-of-Day Policy Control — Stage 3 (`chrono_harness/plane_c_laya_v2.py`)**
   Attaches a zero-initialized 71K-parameter bottleneck adapter to a frozen 421M pretrained decision model (`Laya`) to dynamically weight 8 candidate forecast combinations across four 6-hour time-of-day blocks under counterfactual MAE + RLCD updates, month-stratified replay (420 d), chronological out-of-sample (OOS) rollback, and delayed-feedback Hedge mixing (complemented by a lightweight **Deterministic Mode** using $1.08\text{ GB}$ VRAM).

---

## Repository Structure

```text
TSFM-Harness/
├── chrono_harness/                 # Core 4-pillar operational framework package
│   ├── fook_ontology.py            # Declarative ontology loader O=(P,G,R,M)
│   ├── business_layer.py           # Physical transforms & JSON compiler
│   ├── diagnostics_library.py      # Stage 1 hard-fault probes & statistical detectors
│   ├── feature_library.py          # Exogenous feature & calendar harmonic builders
│   ├── tsfm_forward_selector.py    # Stage 1 O(K) bidirectional covariate selector
│   ├── sandbox_and_gate.py         # Stage 2 risk monitor (R_t) & zero-weight gates
│   ├── phase5_chronos2_harness.py  # End-to-end daily causal loop & TailACI calibrator
│   ├── plane_c_laya_v2.py          # Stage 3 Laya adapter, stratified replay, OOS rollback, Hedge
│   └── deep_baselines.py           # Online & Year-1 deep baselines (DLinear, PatchTST, iTransformer, TiDE)
├── ontologies/                     # Code-free declarative JSON domain specifications
│   ├── hf_energy_nwp_ontology.json # Solar, Wind, Distribution Load, Spot Price
│   ├── power_grid_ontology.json    # National Grid Load (OPSD), Equipment Oil Temp (ETT)
│   ├── heldout_nonenergy_ontology.json # Unseen Traffic, Freeway Speed, Air Quality, Meteorology
│   └── README.md                   # Schema guide for onboarding new domains
├── tsfm_eval/                      # Shared causal loaders, black-box backbone runners & metrics
│   ├── data_loader.py              # Strictly causal stream loader (H=24h, Δ=27h, L_mat=3d)
│   ├── hf_energy_loader.py         # Public benchmark fetchers & preprocessing
│   ├── benchmark_builder.py        # 22-clean + 3-fault + 4-unseen suite construction
│   ├── tsfm_runner.py              # Unified black-box TSFM runner (Chronos-2, TimesFM, Chronos-Bolt, Sundial)
│   ├── harness_methods.py          # External wrapper baselines (ELF, DeltaAdapter, ACI, AgACI)
│   └── metrics.py                  # MASE, CRPS, active-hour CovGap80, Winkler80 & phase splits
├── scripts/                        # Reproducibility & experiment entry points
│   ├── reproduce_tables.py         # [CPU, <3s] Verify all tables & Friedman/Holm-Wilcoxon tests
│   ├── reproduce_figures.py        # [CPU, <5s] Regenerate vector PDF & 300-DPI PNG Figs. 2–5
│   ├── run_main_harness.py         # End-to-end TSFM-Harness evaluation (Det, Frozen, Unhedged, Laya)
│   ├── run_baselines.py            # Tier 1 / 3 / 4 external baselines & wrappers
│   ├── run_deep_baselines.py       # Tier 2 online & offline Year-1 deep forecasters
│   ├── run_stage3_traces.py        # Dump cached causal representations for Stage 3 dissection
│   ├── run_stage3_ablation.py      # RLCD, guard, non-contextual mirror-descent, and LODO controls
│   ├── run_stage3_multiseed.py     # 5-seed (42–46) Stage 3 stability verification
│   ├── run_cross_backbone.py       # Single-TSFM portability (Chronos-2, TimesFM-3.0, Chronos-Bolt)
│   ├── run_same_pipeline_cal.py    # Same-pipeline TailACI vs. Additive ACI vs. AgACI control
│   ├── run_year2_datarich.py       # Year-2 data-rich crossover & 8-quarter evolution (13 series)
│   ├── run_sensitivity.py          # Hyperparameter sensitivity sweeps
│   ├── run_lora_comparison.py      # Chronos-2 + LoRA vs. TSFM-Harness comparison
│   ├── run_delay_horizon.py        # Observation delay (0/12/27h) & sub-horizon slice analysis
│   ├── run_heldout_nonenergy.py    # Code-free onboarding of 4 unseen non-energy benchmarks
│   └── run_efficiency_profile.py   # Isolated-process GPU VRAM & latency benchmark
├── results/                        # Lightweight archived paper summary CSVs (21 files, 0.8 MB)
├── tests/                          # Unit test suite (causal invariants, gates, ontology, harness)
├── assets/fig1_architecture.png    # Architecture schematic
├── protocol.json                   # Strict causal operational contract
├── requirements.txt
├── pyproject.toml
└── LICENSE                         # Apache-2.0
```

---

## Quick Start (CPU Only — No GPU Required)

### 1. Environment Setup

```bash
git clone https://github.com/ShiJian1995/TSFM-harness.git
cd TSFM-harness
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Unit Tests

Verify causal maturation invariants, fault probes, zero-weight gates, bidirectional selection, and end-to-end harness logic:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
*(Note: `test_laya_and_tsfm_api_smoke.py` requires optional GPU packages `torch` and `laya`; run all CPU unit tests individually or install GPU extras below.)*

### 3. Instant Paper Table & Figure Reproduction (`< 10 seconds` on CPU)

All 21 aggregated CSV summaries from the paper are archived in `results/` (`0.8 MB` total). Reproduce every reported table, Friedman/Holm–Bonferroni Wilcoxon test, 5-seed variance check, and publication figure without downloading checkpoints:

```bash
# Reproduce Table II, Table III (Parts A & B), 5-seed stability, Year-2 crossover, and Held-Out Non-Energy audit
python scripts/reproduce_tables.py

# Regenerate vector PDFs and 300-DPI PNGs of Figs. 2–5 into figures/
python scripts/reproduce_figures.py
```

---

## Headline Results Summary (22 Distinct Clean Benchmarks + 3 Fault Stress Tests)

All evaluations obey the strict causal day-ahead contract in `protocol.json`: horizon $H = 24\text{ h}$, observation latency $\Delta = 27\text{ h}$ (maturation lag $L_{\text{mat}} = 3$ days), 7-day cold start, zero cross-dataset state transfer, and zero multi-TSFM ensembling.

| Method | Mean MASE ↓ | Gain vs. Chronos-2 ↑ | CRPS ↓ | Active $\text{CovGap}_{80}$ ↓ | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Chronos-2 Base (Single Frozen) | 0.980 | +0.000% | 0.768 | 0.046 | 1.08 GB |
| C2 + Additive ACI | 0.980 | +0.000% | 0.768 | **0.006** | 1.08 GB |
| C2 + ELF (Online Linear) | 0.981 | −0.252% | 0.769 | 0.048 | 1.08 GB |
| C2 + DeltaAdapter | 0.987 | −0.836% | 0.775 | **0.006** | 1.08 GB |
| TSFM-Harness (Deterministic Mode) | 0.949 | +4.077% | 0.749 | 0.007 | 1.08 GB |
| TSFM-Harness (Unhedged Laya) | **0.943** | +4.523% | **0.744** | **0.006** | 2.07 GB |
| **TSFM-Harness (Full Stage 3)** | **0.943** | **+4.650%** | **0.744** | **0.006** | 2.07 GB |

- **Statistical Significance (22 Clean Benchmarks):** Full TSFM-Harness significantly outperforms all 17 external baselines, Deterministic Mode ($p_{\text{Holm}} = 1.39 \times 10^{-3}$), and Frozen Laya ($p_{\text{Holm}} = 6.39 \times 10^{-4}$).
- **Sensor-Fault Stress Tests (3 Derived Series):** Reduces MASE from `1.416` to `1.181` (**+14.88%** gain; ablating sanitization on Deterministic Mode drops gain from `+14.62%` to `+11.48%`).
- **Year-2 Data-Rich Resilience (13 Two-Year Series):** Attains MASE `0.712` (`+5.59%` gain), outperforming offline Year-1-trained DLinear, PatchTST, iTransformer, and TiDE across every clean domain ($p_{\text{Holm}} \le 0.0139$).
- **Cross-Backbone Portability (5 Clean Domains, Zero Ensembling):** `+6.62%` on Chronos-2, `+23.34%` on TimesFM-3.0, and `+26.13%` on Chronos-Bolt.

---

## Full End-to-End GPU Reproduction

To re-run live GPU experiments from scratch, install PyTorch (CUDA) plus the optional TSFM/Laya packages listed in `requirements.txt` (`chronos-forecasting`, `timesfm`, `laya`, `transformers`, `huggingface-hub`; if running local TimesFM-2.5 from source, optionally export `TIMESFM_SRC=/path/to/timesfm/src`).

| Research Question | Experiment | Command |
| :--- | :--- | :--- |
| **RQ1** | Main TSFM-Harness & stage ablations | `python scripts/run_main_harness.py` |
| **RQ1** | Tier 1 / 3 / 4 external baselines & wrappers | `python scripts/run_baselines.py` |
| **RQ1** | Tier 2 online & offline Year-1 deep models | `python scripts/run_deep_baselines.py` |
| **RQ2** | Same-pipeline calibration control (TailACI vs. Add. ACI / AgACI) | `python scripts/run_same_pipeline_cal.py` |
| **RQ2** | Stage 3 trace dump, RLCD/guard/non-contextual/LODO ablations | `python scripts/run_stage3_traces.py && python scripts/run_stage3_ablation.py` |
| **RQ2** | 5-seed Stage 3 stability audit (seeds 42–46) | `python scripts/run_stage3_multiseed.py` |
| **RQ3** | Year-2 crossover & 8-quarter continual evolution | `python scripts/run_year2_datarich.py` |
| **RQ3** | Chronos-2 + LoRA vs. TSFM-Harness | `python scripts/run_lora_comparison.py` |
| **RQ4** | Single-TSFM cross-backbone portability | `python scripts/run_cross_backbone.py` |
| **RQ4** | Hyperparameter sensitivity & delay/sub-horizon sweeps | `python scripts/run_sensitivity.py && python scripts/run_delay_horizon.py` |
| **RQ4** | 4 unseen non-energy benchmarks (code-free JSON onboarding) | `python scripts/run_heldout_nonenergy.py` |
| **RQ4** | Isolated-process GPU VRAM & latency benchmark | `python scripts/run_efficiency_profile.py` |

---

## Extending TSFM-Harness to New Domains or New Frozen TSFMs

- **Adding a new domain (zero code changes):** Define physical bounds, neighbor graph, legal fault actions, and similarity axes in a JSON file under `ontologies/`. See [`ontologies/README.md`](ontologies/README.md) and `scripts/run_heldout_nonenergy.py` for a complete worked example.
- **Plugging in a new frozen TSFM backbone:** Because TSFM-Harness interacts with any backbone purely through point + quantile outputs $(\hat{\mathbf{y}}_t^{\text{base}}, \mathbf{q}_t^{\text{base}}) = f_{\text{TSFM}}(\mathbf{c}_t, \mathbf{X}_t)$, add a single black-box inference wrapper in `tsfm_eval/tsfm_runner.py` returning shape `(N, H)` point forecasts and `(N, 9, H)` quantiles ($q_{0.1}\text{--}q_{0.9}$).

---

## License

Released under the [Apache License 2.0](LICENSE).
