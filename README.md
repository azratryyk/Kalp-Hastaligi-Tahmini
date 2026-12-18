# Kalp Hastalığı Tahmini — Makine Öğrenmesi Modeli

**Ders:** Proje Yazma Becerileri — Kayseri Üniversitesi, Yazılım Mühendisliği  
**Hazırlayan:** Ayşe Azra Tiryaki  
**Veri Seti:** UCI Heart Disease (Cleveland Alt Kümesi — 303 gözlem, 13 klinik özellik)

> **Akademik ve Tıbbi Uyarı:** Bu proje eğitim ve araştırma amaçlıdır. Üretilen sınıflandırma çıktıları tıbbi tanı koymaz, tedavi önermez ve hekim görüşünün yerini almaz.

## Proje Aşaması (Hafta 1)
Bu aşamada UCI Cleveland veri seti üzerinde ön işleme, beş makine öğrenmesi sınıflandırıcısının karşılaştırmalı eğitimi, 5-katlı katmanlı çapraz doğrulama (Stratified 5-Fold CV) ve seçilen **Random Forest** modelinin dışa aktarımı (`models/*.joblib`) tamamlanmıştır.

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
pip install scikit-learn pandas joblib matplotlib
python main.py
```

Çalıştırma sonrasında değerlendirme tabloları ve karmaşıklık matrisleri `results/` klasörüne, eğitilmiş `Pipeline` modelleri `models/` klasörüne kaydedilir.
