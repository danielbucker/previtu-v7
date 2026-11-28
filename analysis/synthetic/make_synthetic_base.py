"""Generate a SYNTHETIC harmonized database (structure of version 2.2.2) to run the analysis notebooks.

No patient record is used or reproduced. Every value is drawn at random from simple parametric
distributions whose marginal frequencies approximate the aggregate counts of the published data
dictionary; dependence between predictors and the outcome is induced by an invented latent model.
Results obtained on this file are NOT the results of the article and must not be interpreted clinically.

Usage:
    python make_synthetic_base.py --out ./synthetic_drive/base_harmonizada_v2 [--n 148585] [--seed 42]
Then run the notebooks with the environment variable PASTA_GPT pointing to ./synthetic_drive
(start with 00_congelar_base_harmonizada.ipynb).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

VERSAO = "2.2.2"   # the notebooks check this label; the file is synthetic regardless of the label
ORD = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0])


def ordinal(rng, n, probs):
    p = np.asarray(probs, float); return rng.choice(ORD, size=n, p=p / p.sum())


def gram_ordinal(rng, present):
    out = np.zeros(present.size)
    k = int(present.sum())
    out[present] = rng.choice([1, 2, 3, 4, 5], size=k, p=[0.02, 0.17, 0.25, 0.33, 0.23])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=148585)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    n = a.n

    # --- synthetic patients and requests (years 2011–2024) ---
    rows_pid, rows_year = [], []
    pid = 0
    while len(rows_pid) < n:
        pid += 1
        first = rng.integers(2011, 2023) if rng.random() < 0.89 else rng.integers(2023, 2025)
        k = min(1 + rng.geometric(0.45) - 1, 30)
        yrs = np.minimum(first + rng.integers(0, 4, size=k), 2024)
        rows_pid += [f"SYN_P{pid:06d}"] * k
        rows_year += list(yrs)
    B = pd.DataFrame({"id_paciente": rows_pid[:n], "ano": np.array(rows_year[:n], int)})
    B = B.sample(frac=1, random_state=a.seed).reset_index(drop=True)
    B.insert(0, "id_pedido", [f"SYN_R{i:07d}" for i in range(1, n + 1)])
    dev = B["ano"] <= 2022
    seen = set(B.loc[dev, "id_paciente"])
    B["conjunto"] = np.where(dev, "desenvolvimento",
                    np.where(~B["id_paciente"].isin(seen), "teste_temporal", "teste_excluido_paciente_ja_visto"))

    # --- demographics and setting ---
    age = np.clip(rng.gamma(2.2, 20.0, n), 0, 109).round(2)
    fem = (rng.random(n) < 0.645).astype(int)
    orig = rng.choice(["AMB", "PA", "INT"], size=n, p=[0.588, 0.209, 0.203])

    # --- invented latent model for the outcome ---
    lin = -1.45 + 0.012 * (age - 43) + 0.25 * fem + np.select([orig == "INT", orig == "PA"], [0.35, 0.15], 0.0)
    y = (rng.random(n) < 1 / (1 + np.exp(-lin))).astype(int)
    pos = y == 1

    def by_y(f_pos, f_neg):
        out = np.empty(n); out[pos] = f_pos(pos.sum()); out[~pos] = f_neg((~pos).sum()); return out

    B["cultura_positiva"] = y
    B["idade_anos"] = age
    B["sexo_feminino"] = fem
    B["origem_ambulatorio"] = (orig == "AMB").astype(int)
    B["origem_pronto_atendimento"] = (orig == "PA").astype(int)
    B["origem_internacao"] = (orig == "INT").astype(int)
    B["ph"] = np.clip(np.round(rng.normal(6.2, 0.8, n) * 2) / 2, 5, 9)
    B["densidade"] = np.clip(np.round(rng.normal(1.016, 0.007, n), 3), 1.000, 1.060)
    B["leucocitos_sedimento"] = by_y(lambda k: np.minimum(np.round(rng.lognormal(3.0, 1.3, k)), 100),
                                     lambda k: np.minimum(np.round(rng.lognormal(0.7, 1.0, k)), 100))
    B["hemacias_sedimento"] = np.minimum(np.round(rng.lognormal(0.5, 1.2, n) + 2 * y), 100)
    B["esterase_fita"] = by_y(lambda k: ordinal(rng, k, [25, 10, 15, 18, 32, 0.01]),
                              lambda k: ordinal(rng, k, [84, 7, 5, 2.5, 1.5, 0.001]))
    B["hemoglobina_fita"] = by_y(lambda k: ordinal(rng, k, [45, 17, 12, 10, 16, 0.02]),
                                 lambda k: ordinal(rng, k, [70, 14, 7, 4, 5, 0.01]))
    B["glicose_fita"] = ordinal(rng, n, [93.4, 2.4, 1.2, 1.2, 1.2, 0.7])
    B["nitrito"] = by_y(lambda k: (rng.random(k) < 0.30).astype(float), lambda k: (rng.random(k) < 0.012).astype(float))
    B["flora_bacteriana"] = by_y(lambda k: rng.choice([0, 1, 2, 3], size=k, p=[0.0002, 0.12, 0.33, 0.5498]),
                                 lambda k: rng.choice([0, 1, 2, 3], size=k, p=[0.0002, 0.68, 0.29, 0.0298]))
    bgn = np.where(pos, rng.random(n) < 0.70, rng.random(n) < 0.04)
    cgp = np.where(pos, rng.random(n) < 0.12, rng.random(n) < 0.03)
    bgp = rng.random(n) < 0.15
    lev = rng.random(n) < 0.009
    B["gram_bgn"] = gram_ordinal(rng, bgn)
    B["gram_bgp"] = gram_ordinal(rng, bgp)
    B["gram_cgp"] = gram_ordinal(rng, cgp)
    B["gram_cgn"] = gram_ordinal(rng, rng.random(n) < 0.0001)
    B["gram_cocobacilo_gn"] = gram_ordinal(rng, rng.random(n) < 0.0003)
    B["gram_levedura"] = gram_ordinal(rng, lev)
    B["gram_pseudohifa"] = (rng.random(n) < 0.0016).astype(int)
    B["gram_cgp_cachos"] = ((B["gram_cgp"] > 0) & (rng.random(n) < 0.15)).astype(int)
    B["mes"] = rng.integers(1, 13, n)
    B["proteina_fita"] = ordinal(rng, n, [56.7, 21.5, 14.4, 6.1, 1.1, 0.1])
    B["cetona_fita"] = ordinal(rng, n, [92.1, 4.3, 2.2, 0.8, 0.4, 0.04])
    B["bilirrubina_fita"] = ordinal(rng, n, [94.0, 0.9, 3.3, 1.2, 0.5, 0.001])
    B["urobilinogenio_fita"] = ordinal(rng, n, [87.6, 0.06, 9.7, 1.9, 0.6, 0.2])
    B["muco"] = rng.choice([0, 1, 2, 3], size=n, p=[0.060, 0.732, 0.141, 0.067])
    cor = rng.choice(["amarela", "ambar", "incolor", "vermelha", "marrom", "outra"], size=n,
                     p=[0.9657, 0.0204, 0.0046, 0.0033, 0.0030, 0.0030])
    for c in ["amarela", "ambar", "incolor", "vermelha", "marrom", "outra"]:
        B[f"cor_{c}"] = (cor == c).astype(int)
    B["n_isolados"] = np.where(pos, rng.choice([1, 2, 3], size=n, p=[0.89, 0.10, 0.01]), 0)
    B["cor_ausente"] = (rng.random(n) < 0.278).astype(int)

    for c in B.columns:
        if c in ("id_pedido", "id_paciente", "conjunto"):
            continue
        if (B[c] % 1 == 0).all():
            B[c] = B[c].astype("int16")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    nome = f"base_harmonizada_v{VERSAO}_INDIVIDUAL_nao_compartilhar.csv.gz"   # name expected by the notebooks
    B.to_csv(out / nome, sep=";", index=False, compression="gzip")
    conj = {k: int(v) for k, v in B["conjunto"].value_counts().items()}
    resumo = {"versao": VERSAO, "n_final": int(n), "conjunto": conj,
              "positividade_pct": round(100 * float(y.mean()), 2), "sha256_base_bruta": None,
              "SINTETICA": "synthetic data generated by make_synthetic_base.py; no patient records"}
    (out / "resumo_agregado.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Synthetic base written to {out / nome}: n = {n:,}; {conj}; positivity {resumo['positividade_pct']}%")


if __name__ == "__main__":
    main()
