from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RF_MODEL_PATH = MODELS_DIR / "random_forest.joblib"

# Eğitimdeki sütun sırası (main.py ile birebir aynı olmalıdır)
FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

FEATURE_LABELS_TR = {
    "age": "Yaş",
    "sex": "Cinsiyet",
    "cp": "Göğüs ağrısı tipi",
    "trestbps": "Dinlenme kan basıncı",
    "chol": "Serum kolesterolü",
    "fbs": "Açlık kan şekeri > 120 mg/dl",
    "restecg": "Dinlenme EKG sonucu",
    "thalach": "Maksimum kalp hızı",
    "exang": "Egzersize bağlı anjina",
    "oldpeak": "ST depresyonu",
    "slope": "ST segment eğimi",
    "ca": "Floroskopi büyük damar sayısı",
    "thal": "Talyum testi sonucu",
}

_RF_PIPELINE: Any = None
_FEATURE_IMPORTANCES: list[dict[str, Any]] = []


class ClinicalInput(BaseModel):
    """Cleveland veri setinin 13 klinik girdisini doğrulayan Pydantic şeması."""

    age: float = Field(..., ge=18, le=110, description="Yaş (18–110 yıl)")
    sex: int = Field(..., ge=0, le=1, description="Cinsiyet (0: Kadın, 1: Erkek)")
    cp: int = Field(..., ge=1, le=4, description="Göğüs ağrısı tipi (1–4)")
    trestbps: float = Field(..., ge=70, le=260, description="Dinlenme kan basıncı (mm Hg)")
    chol: float = Field(..., ge=100, le=650, description="Serum kolesterolü (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Açlık kan şekeri > 120 mg/dl (0 veya 1)")
    restecg: int = Field(..., ge=0, le=2, description="Dinlenme EKG sonucu (0, 1, 2)")
    thalach: float = Field(..., ge=50, le=230, description="Ulaşılan maksimum kalp hızı")
    exang: int = Field(..., ge=0, le=1, description="Egzersize bağlı anjina (0 veya 1)")
    oldpeak: float = Field(..., ge=0.0, le=10.0, description="ST depresyonu")
    slope: int = Field(..., ge=1, le=3, description="ST segment eğimi (1, 2, 3)")
    ca: Optional[int] = Field(
        default=None, ge=0, le=3, description="Büyük damar sayısı (0–3 veya bilinmiyorsa null)"
    )
    thal: Optional[int] = Field(
        default=None, description="Talyum testi (3, 6, 7 veya bilinmiyorsa null)"
    )

    @field_validator("thal")
    @classmethod
    def validate_thal(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and value not in (3, 6, 7):
            raise ValueError("thal alanı yalnızca 3, 6, 7 veya null olabilir.")
        return value


def load_random_forest() -> Any:
    """Eğitilmiş Random Forest Pipeline'ını uygulama başlarken belleğe bir kez yükler."""
    global _RF_PIPELINE, _FEATURE_IMPORTANCES
    if _RF_PIPELINE is None:
        if not RF_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model dosyası bulunamadı: {RF_MODEL_PATH}. Önce 'python main.py' çalıştırın."
            )
        _RF_PIPELINE = joblib.load(RF_MODEL_PATH)
        rf_model = _RF_PIPELINE.named_steps["model"]
        paired = [
            {
                "code": col,
                "label": FEATURE_LABELS_TR[col],
                "importance_pct": round(float(score) * 100.0, 2),
            }
            for col, score in zip(FEATURE_COLUMNS, rf_model.feature_importances_)
        ]
        _FEATURE_IMPORTANCES = sorted(paired, key=lambda x: x["importance_pct"], reverse=True)
    return _RF_PIPELINE


def get_feature_importances() -> list[dict[str, Any]]:
    load_random_forest()
    return _FEATURE_IMPORTANCES


def predict_heart_disease(data: ClinicalInput) -> dict[str, Any]:
    """Kullanıcı girdisini eğitimdeki sütun sırasıyla Random Forest modeline verir."""
    pipeline = load_random_forest()
    row = {
        "age": float(data.age),
        "sex": float(data.sex),
        "cp": float(data.cp),
        "trestbps": float(data.trestbps),
        "chol": float(data.chol),
        "fbs": float(data.fbs),
        "restecg": float(data.restecg),
        "thalach": float(data.thalach),
        "exang": float(data.exang),
        "oldpeak": float(data.oldpeak),
        "slope": float(data.slope),
        "ca": np.nan if data.ca is None else float(data.ca),
        "thal": np.nan if data.thal is None else float(data.thal),
    }

    df_input = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    pred_class = int(pipeline.predict(df_input)[0])
    raw_proba_pct = round(float(pipeline.predict_proba(df_input)[0][1]) * 100.0, 1)
    imputed_fields = [f for f, v in [("ca", data.ca), ("thal", data.thal)] if v is None]

    return {
        "model": "Random Forest",
        "prediction": pred_class,
        "label": "Hastalık bulgusu var" if pred_class == 1 else "Hastalık bulgusu yok",
        "raw_probability_pct": raw_proba_pct,
        "imputed_fields": imputed_fields,
        "disclaimer": (
            "Bu çıktı eğitim ve karar destek amaçlıdır; tıbbi tanı koymaz. "
            "Ham model olasılığı kalibre edilmemiştir ve gerçek klinik risk yüzdesi değildir."
        ),
    }
