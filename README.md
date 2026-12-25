# Kalp Hastalığı Tahmini — KardiyoDesk

**Ders:** Proje Yazma Becerileri — Kayseri Üniversitesi, Yazılım Mühendisliği  
**Hazırlayan:** Ayşe Azra Tiryaki  
**Veri Seti:** UCI Heart Disease (Cleveland Alt Kümesi — 303 gözlem, 13 klinik özellik)  
**Seçilen Model:** Random Forest (`n_estimators=200`, `random_state=42`)

> **Akademik ve Tıbbi Uyarı:** Bu proje eğitim ve araştırma amaçlıdır. Üretilen sınıflandırma çıktıları tıbbi tanı koymaz, tedavi önermez ve hekim görüşünün yerini almaz.

## Geliştirme Aşamaları

### Hafta 1 — Veri Analizi ve Model Eğitimi
- UCI Cleveland veri seti ön işleme, 5 sınıflandırıcının karşılaştırmalı eğitimi, 5-katlı katmanlı çapraz doğrulama ve `.joblib` dışa aktarımı (`main.py`, `data/`, `models/`, `results/`).

### Hafta 2 — FastAPI Sunucusu ve Random Forest Tahmin API'si
- `predictor.py`: Eğitilmiş `Random Forest` Pipeline'ının başlangıçta bir kez yüklenmesi, 13 klinik alan için Pydantic doğrulaması (`ClinicalInput`), eksik `ca`/`thal` değerlerinin `SimpleImputer` için `NaN` olarak aktarılması ve özellik önemlerinin okunması.
- `app.py`: FastAPI servisi ve uç noktalar:
  - `GET /` — Servis özeti
  - `GET /health` — Model yükleme sağlık kontrolü
  - `GET /api/model-info` — Seçilen model metrikleri ve 13 özelliğin önem sırası
  - `POST /api/predict` — Canlı Random Forest tahmin uç noktası
  - `GET /docs` — Etkileşimli Swagger API dokümantasyonu

### Test ve 5-Fold CV Özeti
| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | 5-Fold CV Accuracy |
|---|---:|---:|---:|---:|---:|
| **Random Forest** *(Seçilen Model)* | **%90,16** | %84,38 | %96,43 | **%90,00** | %81,39 ± 1,43 |
| Logistic Regression | %86,89 | %81,25 | %92,86 | %86,67 | **%82,64 ± 1,72** |
| ANN (MLP) | %86,89 | %79,41 | %96,43 | %87,10 | %76,44 ± 3,16 |
| SVM | %85,25 | %80,65 | %89,29 | %84,75 | %82,23 ± 2,49 |
| Decision Tree | %73,77 | %67,65 | %82,14 | %74,19 | %69,81 ± 2,37 |

## Kurulum ve Çalıştırma

```powershell
# 1. Bağımlılıkları kurun
pip install -r requirements.txt

# 2. (Gerekirse) Modelleri yeniden eğitip kaydedin
python main.py

# 3. FastAPI sunucusunu başlatın
python -m uvicorn app:app --reload
```

Sunucu çalıştıktan sonra etkileşimli test ekranı için tarayıcıda `http://127.0.0.1:8000/docs` adresini açabilirsiniz.
