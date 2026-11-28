"""Minimal, auditable inference for the frozen PreviTU v7 models.

Two models are available:
  * "sem_gram": urinalysis (dipstick + sediment microscopy), age, sex and care setting.
  * "com_gram": the same inputs plus four qualitative Gram stain findings.

The serialized scikit-learn pipelines are verified against the SHA-256 recorded in
their model cards before use. Categorical inputs outside the training contract raise
an error, because the one-hot encoder would otherwise ignore them silently.

Not for clinical use without local recalibration and local threshold derivation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
VIAS = ("sem_gram", "com_gram")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class PreviTU:
    """Load a frozen PreviTU v7 model and predict the probability of a positive urine culture."""

    def __init__(self, via: str = "sem_gram", threshold_rule: str = "sensibilidade_95",
                 model_dir: Path | str = MODEL_DIR):
        if via not in VIAS:
            raise ValueError(f"via must be one of {VIAS}")
        model_dir = Path(model_dir)
        artefact = model_dir / f"previtu_v7_hgb_{via}.joblib"
        self.card = json.loads((model_dir / f"model_card_v7_{via}.json").read_text(encoding="utf-8"))
        self.sha256 = _sha256(artefact)
        expected = self.card["hashes"]["modelo_sha256"]
        if self.sha256 != expected:
            raise RuntimeError(f"SHA-256 mismatch for {artefact.name}: {self.sha256} != {expected}")
        package = joblib.load(artefact)
        self.pipeline = package["pipeline"]
        self.numeric = list(package["variaveis_numericas"])
        self.categorical = list(package["variaveis_categoricas"])
        self.version = str(package["versao"])
        self.thresholds = dict(package["limiares"])
        self.threshold = float(self.thresholds[threshold_rule])
        prep = self.pipeline.named_steps["prep"]
        encoder = prep.named_transformers_["cat"].named_steps["onehot"]
        self.categories = {c: set(map(str, cats)) for c, cats in zip(self.categorical, encoder.categories_)}

    @property
    def inputs(self) -> list[str]:
        """Columns expected by the model (GRAVID_DESVIO_QUAD is derived automatically)."""
        return [c for c in self.numeric + self.categorical if c != "UROT__GRAVID_DESVIO_QUAD"]

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.copy()
        if "UROT__GRAVID_DESVIO_QUAD" not in X.columns:
            X["UROT__GRAVID_DESVIO_QUAD"] = (pd.to_numeric(X["UROT__GRAVID"], errors="coerce") - 1.015) ** 2
        missing = [c for c in self.numeric + self.categorical if c not in X.columns]
        if missing:
            raise KeyError(f"Missing input columns: {missing}")
        X = X[self.numeric + self.categorical]
        for c in self.numeric:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        for c in self.categorical:
            seen = set(X[c].dropna().astype(str).unique())
            outside = seen - self.categories[c]
            if outside:
                raise ValueError(f"{c}: values outside the v7 contract {sorted(outside)}; "
                                 f"accepted: {sorted(self.categories[c])}")
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        return X

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probability of a positive urine culture for each row."""
        return self.pipeline.predict_proba(self._prepare(df))[:, 1]

    def classify(self, df: pd.DataFrame) -> pd.DataFrame:
        """Probability and rule-out flag at the frozen threshold (development-site threshold)."""
        p = self.predict_proba(df)
        return pd.DataFrame({"probability": p, "below_threshold": p < self.threshold})
