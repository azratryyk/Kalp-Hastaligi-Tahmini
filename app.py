from contextlib import asynccontextmanager

from fastapi import FastAPI

from predictor import (
    ClinicalInput,
    FEATURE_COLUMNS,
    get_feature_importances,
    load_random_forest,
    predict_heart_disease,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Uygulama başlarken Random Forest modeli belleğe bir kez yüklenir
    load_random_forest()
    yield


app = FastAPI(
    title="KardiyoDesk — Kalp Hastalığı Tahmin API",
    description=(
        "UCI Cleveland veri seti üzerinde eğitilen Random Forest modeli için "
        "FastAPI tahmin ve model bilgi servisi (Hafta 2)."
    ),
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/")
async def root():
    return {
        "service": "KardiyoDesk API",
        "stage": "Hafta 2 — FastAPI & Random Forest Tahmin Servisi",
        "model": "Random Forest (n_estimators=200)",
        "docs_url": "/docs",
    }


@app.get("/health")
async def health_check():
    load_random_forest()
    return {"status": "ok", "model_loaded": True}


@app.get("/api/model-info")
async def model_info():
    return {
        "selected_model": "Random Forest",
        "dataset": "UCI Heart Disease — Cleveland (303 kayıt, 13 özellik)",
        "features": FEATURE_COLUMNS,
        "test_metrics": {
            "accuracy": 90.16,
            "precision": 84.38,
            "recall": 96.43,
            "f1": 90.00,
        },
        "cv_5fold_accuracy": "81.39 ± 1.43",
        "feature_importances": get_feature_importances(),
    }


@app.post("/api/predict")
async def api_predict(payload: ClinicalInput):
    return predict_heart_disease(payload)
