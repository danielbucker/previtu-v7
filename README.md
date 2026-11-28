# PreviTU v7

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24629113.svg)](https://doi.org/10.5281/zenodo.24629113)

Frozen models that estimate the probability of a positive urine culture from routine urinalysis, developed at Hospital das Clínicas, Universidade Federal de Minas Gerais (HC-UFMG), Brazil.

> **Research use only.** Not for clinical use without local recalibration and local threshold derivation. No patient data are included in this repository.

## Models

| Model | Inputs | Temporal validation, HC-UFMG 2023–2024 (n = 9,425) | High-sensitivity threshold |
|---|---|---|---|
| `sem_gram` | urinalysis, age, sex, care setting | AUROC 0.886, Brier 0.092 | 5.43% |
| `com_gram` | the above + 4 qualitative Gram stain findings | AUROC 0.924, Brier 0.063 | 4.56% |

- Algorithm: `HistGradientBoostingClassifier` (scikit-learn 1.7.2), learning rate 0.04, 31 maximum leaf nodes, 60 minimum samples per leaf, maximum 250 iterations. scikit-learn's default early stopping (`early_stopping="auto"`, 10% internal validation split, patience 10) was active, so the final models contain 227 (`sem_gram`) and 234 (`com_gram`) trees.
- Development: 131,945 urine culture requests, 2011–2022 (harmonized database v2.2.2). Temporal test: 9,425 requests from patients not seen during development, 2023–2024.
- Missing numeric inputs are imputed with the development median and flagged with a missing-value indicator.
- The high-sensitivity threshold was fixed on out-of-fold development predictions to reach a sensitivity of at least 95%.
- Full input contract, thresholds and hashes: `model/model_card_v7_*.json` (field names in Portuguese).

## Input contract (summary)

| Variable | Coding |
|---|---|
| `Idade_anos` | age in years |
| `Sexo` | `F` or `M` |
| `Origem` | `AMB` (outpatient/other), `PA` (emergency), `INT` (inpatient) |
| `UROT__GRAVID` | specific gravity, 1.000–1.060 (`UROT__GRAVID_DESVIO_QUAD` is derived automatically) |
| `UROT__PH` | pH 4.0–9.5 |
| `UROT__GLIC`, `UROT__HEMOGL`, `UROT__ESTERASE` | dipstick: 0, 0.5 (trace), 1, 2, 3, 4 |
| `UROT__NITRIT` | `NEGATIVO` or `POSITIVO` |
| `UROT__SEDLEU`, `UROT__SEDHEM` | leukocytes / erythrocytes per high-power field (0–100; "numerous" = 100; ranges as midpoint) |
| `UROT__FLORA` | bacterial flora: 0 absent, 1 scant, 2 moderate, 3 increased |
| `gram_bacterias_presentes`, `gram_bgn`, `gram_cgp`, `gram_levedura` | `com_gram` only: bacteria present, Gram-negative rods, Gram-positive cocci, yeasts (0/1) |

Categories outside the contract raise an error instead of being silently ignored by the one-hot encoder.

## Usage

```bash
pip install -r requirements.txt
python examples/example.py      # two synthetic requests
python -m pytest tests          # smoke tests
```

```python
import pandas as pd
from previtu import PreviTU

model = PreviTU(via="sem_gram")           # verifies the model SHA-256 before loading
df = pd.DataFrame([{...}])                 # one row per request, columns as above
model.classify(df)                         # probability and below_threshold flag
```

## Analysis code

The `analysis/` folder contains the notebooks that produced the results of the article (without outputs), the aggregate results and a synthetic data generator; see `analysis/README.md`.

## What changed from version 6

Version 6 (doi:10.5281/zenodo.24538117) stored the flora term "increased" as missing. Version 7 maps it to 3 and was retrained on harmonized database v2.2.2.

## Citation

Bücker DH (2026) PreviTU v7: frozen urine culture prediction models (with and without Gram stain), HC-UFMG. Version 7.0.0. Zenodo. https://doi.org/10.5281/zenodo.24629113 (see also `CITATION.cff`).

## License

MIT.
