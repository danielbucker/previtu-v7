import pandas as pd
from previtu import PreviTU


def _row(**kw):
    base = {"Idade_anos": 50, "Sexo": "F", "Origem": "AMB", "UROT__GRAVID": 1.015, "UROT__PH": 6.0,
            "UROT__GLIC": 0, "UROT__HEMOGL": 0, "UROT__ESTERASE": 0, "UROT__NITRIT": "NEGATIVO",
            "UROT__SEDLEU": 1, "UROT__SEDHEM": 1, "UROT__FLORA": 0,
            "gram_bacterias_presentes": 0, "gram_bgn": 0, "gram_cgp": 0, "gram_levedura": 0}
    base.update(kw)
    return base


def test_both_models_load_and_rank():
    for via in ("sem_gram", "com_gram"):
        m = PreviTU(via)
        df = pd.DataFrame([_row(), _row(UROT__NITRIT="POSITIVO", UROT__FLORA=3, UROT__SEDLEU=100,
                                        UROT__ESTERASE=3, gram_bacterias_presentes=1, gram_bgn=1)])
        p = m.predict_proba(df)
        assert 0 <= p[0] < p[1] <= 1


def test_rejects_unknown_category():
    m = PreviTU("sem_gram")
    try:
        m.predict_proba(pd.DataFrame([_row(UROT__NITRIT="positive")]))
    except ValueError:
        return
    raise AssertionError("unknown category was not rejected")
