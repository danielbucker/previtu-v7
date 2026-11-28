"""Example with two SYNTHETIC requests (invented values, not patient data)."""
import pandas as pd
from previtu import PreviTU

requests = pd.DataFrame([
    # dipstick-negative, scanty flora, few leukocytes
    {"Idade_anos": 35, "Sexo": "F", "Origem": "AMB", "UROT__GRAVID": 1.020, "UROT__PH": 6.0,
     "UROT__GLIC": 0, "UROT__HEMOGL": 0, "UROT__ESTERASE": 0, "UROT__NITRIT": "NEGATIVO",
     "UROT__SEDLEU": 2, "UROT__SEDHEM": 1, "UROT__FLORA": 1},
    # nitrite-positive, increased flora, many leukocytes
    {"Idade_anos": 78, "Sexo": "M", "Origem": "PA", "UROT__GRAVID": 1.012, "UROT__PH": 7.0,
     "UROT__GLIC": 0, "UROT__HEMOGL": 2, "UROT__ESTERASE": 3, "UROT__NITRIT": "POSITIVO",
     "UROT__SEDLEU": 100, "UROT__SEDHEM": 20, "UROT__FLORA": 3},
])

model = PreviTU("sem_gram")
print(model.version, "threshold:", round(model.threshold, 4))
print(model.classify(requests))
