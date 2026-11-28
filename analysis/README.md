# Analysis code, aggregate results and synthetic data

This folder reproduces the analysis pipeline of the article *Can routine urinalysis identify urine culture requests at very low risk? Temporal and external validation of a prediction model in Brazil and the United States* (submitted to the World Journal of Urology).

**No patient data are included.** The notebooks are stored without outputs. The HC-UFMG patient-level data cannot be shared (Research Ethics Committee approval CAAE 67291423.0.0000.5149; Brazilian General Data Protection Law).

## Contents

| Path | Content |
|---|---|
| `notebooks/05_base_harmonizada_v2_2_2.ipynb` | Builds the harmonized database (version 2.2.2) from the laboratory information system exports: parsing of report versions, outcome definition, exclusions, temporal split, missing-data rules |
| `notebooks/00_congelar_base_harmonizada.ipynb` | Freezes the database (SHA-256 and counts); every later notebook stops if the data differ |
| `notebooks/01_4paradigmas_base_harmonizada.ipynb` | Nested cross-validation grouped by patient, four algorithms, two predictor sets (with and without Gram stain), temporal validation, bootstrap, decision curves, permutation importance and SHAP |
| `notebooks/03_exportar_previtu_v7_base_harmonizada.ipynb` | Refits and exports the frozen PreviTU v7 models and model cards (in `../model/`) |
| `notebooks/validacao_externa_taylor_parente_previtu_v7.ipynb` | External validation in the public Yale (Taylor et al., 2018) and Kansas (Dhanda et al., 2023) cohorts, sensitivity analyses for reflex microscopy and local recalibration |
| `results/*.csv` | Aggregate results reported in the article and its Supplementary Information |
| `synthetic/make_synthetic_base.py` | Generates a synthetic database with the structure of version 2.2.2 |

Notebook text and variable names are in Portuguese.

## Running the pipeline on synthetic data

```bash
pip install -r ../requirements.txt   # plus matplotlib, shap and torch for notebook 01
python synthetic/make_synthetic_base.py --out ./synthetic_drive/base_harmonizada_v2
export PASTA_GPT=$PWD/synthetic_drive
# then run, in order: 00 -> 01 -> 03 (the external validation notebook also needs the public external datasets)
```

The synthetic file is drawn from invented distributions that only approximate aggregate frequencies of the data dictionary; it contains no patient record and its results are not those of the article. It keeps the file name expected by the notebooks (`..._INDIVIDUAL_nao_compartilhar`), but it is synthetic.
