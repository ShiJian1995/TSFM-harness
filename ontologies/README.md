# Declarative Domain Configurations (`ontologies/`)

TSFM-Harness decouples domain physics, sensor topology, legal intervention rules, and analog similarity axes from the fixed runtime pipeline via declarative JSON specifications implementing the four-component ontology $\mathcal{O} = (\mathcal{P}, \mathcal{G}, \mathcal{R}, \mathcal{M})$.

## Included Domain Configurations

| File | Covered Domains | Key Physical Bounds ($\mathcal{P}$) & Transforms |
| :--- | :--- | :--- |
| `hf_energy_nwp_ontology.json` | Solar Power, Wind Power, Distribution Load, Electricity Spot Price | Non-negativity, night-zero solar irradiance masks, wind $v^2/v^3$ & air-density power, PV thermal derating, heating/cooling degree-day hinges |
| `power_grid_ontology.json` | National Grid Load (OPSD), Equipment Oil Temperature (ETT) | Non-negativity for grid load, signed bounds for oil temperature, spatial cross-country load neighbors ($\mathcal{G}$), calendar harmonics |
| `heldout_nonenergy_ontology.json` | Urban Traffic, Freeway Speed, Air Quality, Meteorology (4 unseen non-energy series) | Domain-specific non-negativity/unbounded envelopes, zero-code onboarding with zero runtime edits |

## Onboarding a New Domain (Code-Free)

1. Copy one of the existing JSON files in `ontologies/` (e.g., `heldout_nonenergy_ontology.json`).
2. Declare your asset entries under `scenarios` with:
   - `physics` ($\mathcal{P}$): `non_negative`, optional upper/lower physical envelopes, and optional solar night-zero indicator.
   - `neighbors` ($\mathcal{G}$): list of spatially correlated peer sensor IDs (or `[]` for standalone assets).
   - `legal_actions` ($\mathcal{R}$): permitted fault-handling actions (`clean`, `shield`, `pass`).
   - `similarity_axes` ($\mathcal{M}$): historical and exogenous channels used for multi-scale analog retrieval.
3. Pass the new JSON path to `chrono_harness.business_layer` / `chrono_harness.fook_ontology`—no runtime or backbone code changes are required.
