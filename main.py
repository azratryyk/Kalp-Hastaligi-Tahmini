import pandas as pd

# Veri setini yükle
dosya_yolu = "data/processed.cleveland.data"

df = pd.read_csv(
    dosya_yolu,
    header=None,
    na_values="?"
)

# Veri setini incele
print("İlk 5 satır:")
print(df.head())

print("\nVeri setinin boyutu:")
print(df.shape)

print("\nEksik değer sayıları:")
print(df.isnull().sum())

# Sütun isimlerini tanımla
columns = [
    "age", "sex", "cp", "trestbps",
    "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca",
    "thal", "target"
]

df.columns = columns

print("\nSütun isimleri:")
print(df.columns.tolist())

print("\nHedef değişken dağılımı:")
print(df["target"].value_counts().sort_index())

print("\nEksik değer bulunan satırlar:")
print(df[df.isnull().any(axis=1)])

# Hedef değişkenini ikili sınıflandırmaya dönüştür
df["target"] = (df["target"] > 0).astype(int)

print("\nYeni hedef değişken dağılımı:")
print(df["target"].value_counts())

print("\nHedef değişken yüzdeleri:")
print(df["target"].value_counts(normalize=True) * 100)

from sklearn.model_selection import train_test_split

# Girdi ve hedef değişkenlerini ayır
X = df.drop("target", axis=1)
y = df["target"]

# Eğitim ve test verilerine ayır
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nEğitim veri boyutu:", X_train.shape)
print("Test veri boyutu:", X_test.shape)

print("\nEğitim hedef dağılımı:")
print(y_train.value_counts())

print("\nTest hedef dağılımı:")
print(y_test.value_counts())

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# Modelleri tanımla
models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("model", RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ))
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("model", DecisionTreeClassifier(random_state=42))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler", StandardScaler()),
        ("model", SVC())
    ]),

    "ANN": Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler", StandardScaler()),
        ("model", MLPClassifier(
            hidden_layer_sizes=(32, 16),
            max_iter=1000,
            random_state=42
        ))
    ])
}

print("\n5 model başarıyla tanımlandı!")

for name in models:
    print(name)


    from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import pandas as pd

# Sonuçları saklamak için liste
results = []

# Her modeli ayrı ayrı eğit ve test et
for name, model in models.items():

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    # Modeli eğit
    model.fit(X_train, y_train)

    # Tahmin yap
    y_pred = model.predict(X_test)

    # Başarı metriklerini hesapla
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # Sonuçları kaydet
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))


# Bütün modellerin karşılaştırma tablosu
results_df = pd.DataFrame(results)

print("\n\nMODEL KARŞILAŞTIRMA TABLOSU")
print(results_df.to_string(index=False))

from sklearn.model_selection import StratifiedKFold, cross_validate

# 5 katlı çapraz doğrulama
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

cv_results = []

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    cv_results.append({
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1-Score": scores["test_f1"].mean()
    })

cv_df = pd.DataFrame(cv_results)

print("\n5 KATLI CAPRAZ DOGRULAMA SONUCLARI")
print(cv_df.to_string(index=False))

# Sonuçları kaydet
results_df.to_csv(
    "results/model_test_results.csv",
    index=False
)

cv_df.to_csv(
    "results/cross_validation_results.csv",
    index=False
)

print("\nSonuclar results klasorune kaydedildi.")

import os
import joblib

# Eğitilmiş Pipeline modellerini web uygulaması için kaydet
os.makedirs("models", exist_ok=True)
for name, model in models.items():
    safe_name = name.lower().replace(" ", "_")
    joblib.dump(model, f"models/{safe_name}.joblib")

print("Modeller models klasörüne .joblib olarak kaydedildi.")

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Her model için karmaşıklık matrisi grafiği
for name, model in models.items():
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Hastalık yok", "Hastalık var"]
    )

    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    safe_name = name.lower().replace(" ", "_")
    plt.savefig(f"results/{safe_name}_confusion_matrix.png", dpi=300)
    plt.close()

# Modellerin doğruluk oranlarını karşılaştırma grafiği
plot_df = results_df.sort_values("Accuracy", ascending=False)

plt.figure(figsize=(9, 5))
plt.bar(plot_df["Model"], plot_df["Accuracy"] * 100)
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 100)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig("results/model_accuracy_comparison.png", dpi=300)
plt.close()

print("Grafikler results klasörüne kaydedildi.")