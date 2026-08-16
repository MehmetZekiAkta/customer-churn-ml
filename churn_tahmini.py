"""Müşteri ayrılma (churn) tahmini için temel makine öğrenmesi akışı.

Amaç:
    Sentetik bir müşteri veri seti oluşturmak; veriyi incelemek, eksik değerleri
    gidermek, öznitelik üretmek, kategorik verileri kodlamak, sayısal verileri
    ölçeklemek ve sınıflandırma modellerini karşılaştırmaktır.

Kullanılan kütüphaneler:
    NumPy, pandas ve scikit-learn.

Çalıştırma:
    1. ``pip install -r requirements.txt``
    2. ``python churn_tahmini.py``
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42


def veri_seti_olustur(satir_sayisi: int = 500) -> pd.DataFrame:
    """Gerçeğe benzer, tekrarlanabilir sentetik müşteri verisi oluşturur."""
    rng = np.random.default_rng(RANDOM_STATE)

    yas = rng.integers(18, 76, satir_sayisi)
    gelir = np.clip(rng.normal(42_000, 16_000, satir_sayisi), 10_000, 110_000)
    abonelik_suresi = rng.integers(1, 121, satir_sayisi)  # ay
    destek_talebi_sayisi = rng.poisson(1.8, satir_sayisi)
    sehir = rng.choice(
        ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya"],
        size=satir_sayisi,
        p=[0.35, 0.22, 0.18, 0.14, 0.11],
    )
    uyelik_tipi = rng.choice(
        ["Temel", "Standart", "Premium"],
        size=satir_sayisi,
        p=[0.45, 0.35, 0.20],
    )

    # Churn tamamen rastgele değildir: kısa abonelik, çok destek talebi ve Temel
    # üyelik ayrılma olasılığını artırır. Böylece modeller anlamlı bir örüntü bulur.
    logit = (
        -1.4
        - 0.018 * (abonelik_suresi - 40)
        + 0.40 * destek_talebi_sayisi
        - 0.000012 * (gelir - 40_000)
        + 0.55 * (uyelik_tipi == "Temel")
        - 0.45 * (uyelik_tipi == "Premium")
        + 0.18 * (yas < 25)
    )
    churn_olasiligi = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, churn_olasiligi)

    veri = pd.DataFrame(
        {
            "yas": yas,
            "gelir": gelir.round(2),
            "abonelik_suresi": abonelik_suresi,
            "destek_talebi_sayisi": destek_talebi_sayisi,
            "sehir": sehir,
            "uyelik_tipi": uyelik_tipi,
            "churn": churn,
        }
    )

    # Eksik değer kontrolü ve doldurma adımını göstermek için hedef değişken
    # dışındaki iki sütuna az sayıda eksik değer eklenir.
    gelir_eksik_indeks = rng.choice(veri.index, size=10, replace=False)
    kalan_indeksler = veri.index.difference(gelir_eksik_indeks)
    sehir_eksik_indeks = rng.choice(kalan_indeksler, size=6, replace=False)
    veri.loc[gelir_eksik_indeks, "gelir"] = np.nan
    veri.loc[sehir_eksik_indeks, "sehir"] = np.nan

    return veri


def oznitelik_uret(veri: pd.DataFrame) -> pd.DataFrame:
    """Ham sütunlardan basit ve açıklanabilir yeni öznitelikler üretir."""
    veri = veri.copy()
    veri["abonelik_yili"] = veri["abonelik_suresi"] / 12
    veri["destek_talebi_var_mi"] = np.where(
        veri["destek_talebi_sayisi"] > 0, "Evet", "Hayır"
    )
    veri["gelir_grubu"] = pd.cut(
        veri["gelir"],
        bins=[-np.inf, 30_000, 55_000, np.inf],
        labels=["Düşük", "Orta", "Yüksek"],
    )
    return veri


def on_isleme_hatti(sayisal_sutunlar: list[str], kategorik_sutunlar: list[str]):
    """Eksik değer, ölçekleme ve one-hot encoding adımlarını tanımlar."""
    sayisal_islemler = Pipeline(
        steps=[
            ("eksik_deger", SimpleImputer(strategy="median")),
            ("olcekleme", StandardScaler()),
        ]
    )
    kategorik_islemler = Pipeline(
        steps=[
            ("eksik_deger", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("sayisal", sayisal_islemler, sayisal_sutunlar),
            ("kategorik", kategorik_islemler, kategorik_sutunlar),
        ]
    )


def metrikleri_hesapla(y_gercek: pd.Series, y_tahmin: np.ndarray) -> dict[str, float]:
    """İkili sınıflandırma metriklerini tek sözlükte döndürür."""
    return {
        "accuracy": accuracy_score(y_gercek, y_tahmin),
        "precision": precision_score(y_gercek, y_tahmin, zero_division=0),
        "recall": recall_score(y_gercek, y_tahmin, zero_division=0),
        "f1_score": f1_score(y_gercek, y_tahmin, zero_division=0),
    }


def main() -> None:
    """Veri üretiminden test değerlendirmesine kadar tüm akışı çalıştırır."""
    veri = veri_seti_olustur()

    print("=" * 65)
    print("1. TEMEL VERİ İNCELEME")
    print("=" * 65)
    print("İlk 5 satır:\n", veri.head())
    print(f"\nVeri boyutu (satır, sütun): {veri.shape}")
    print("\nHedef değişken dağılımı:")
    print(veri["churn"].value_counts().sort_index())
    print("\nHedef değişken yüzdeleri (%):")
    print((veri["churn"].value_counts(normalize=True).sort_index() * 100).round(2))
    print("\nEksik değer sayıları:")
    print(veri.isna().sum())

    veri = oznitelik_uret(veri)
    print("\nÜretilen öznitelikler: abonelik_yili, destek_talebi_var_mi, gelir_grubu")

    X = veri.drop(columns="churn")
    y = veri["churn"]

    # Önce %20 test ayrılır; kalan %80'in %25'i validation olur.
    # Son dağılım: %60 train, %20 validation, %20 test.
    X_gelistirme, X_test, y_gelistirme, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_gelistirme,
        y_gelistirme,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_gelistirme,
    )

    print("\n" + "=" * 65)
    print("2. VERİ BÖLME")
    print("=" * 65)
    print(
        f"Train: {len(X_train)} satır | "
        f"Validation: {len(X_validation)} satır | Test: {len(X_test)} satır"
    )
    print(
        "Churn oranları -> "
        f"Train: {y_train.mean():.3f}, "
        f"Validation: {y_validation.mean():.3f}, Test: {y_test.mean():.3f}"
    )

    sayisal_sutunlar = X.select_dtypes(include="number").columns.tolist()
    kategorik_sutunlar = X.select_dtypes(exclude="number").columns.tolist()

    modeller = {
        "Logistic Regression": LogisticRegression(max_iter=1_000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=7),
    }

    print("\n" + "=" * 65)
    print("3. VALIDATION SONUÇLARI")
    print("=" * 65)
    validation_sonuclari: dict[str, dict[str, float]] = {}

    for model_adi, model in modeller.items():
        pipeline = Pipeline(
            steps=[
                ("on_isleme", on_isleme_hatti(sayisal_sutunlar, kategorik_sutunlar)),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        validation_tahmini = pipeline.predict(X_validation)
        validation_sonuclari[model_adi] = metrikleri_hesapla(
            y_validation, validation_tahmini
        )

    sonuc_tablosu = pd.DataFrame(validation_sonuclari).T
    print(sonuc_tablosu.round(4).to_string())

    # Sınıflar tam dengeli olmadığı için model seçme ölçütü olarak F1 kullanılır.
    en_iyi_model_adi = sonuc_tablosu["f1_score"].idxmax()
    print(f"\nF1-score'a göre seçilen model: {en_iyi_model_adi}")

    # Seçilen model, test verisine dokunmadan train + validation ile yeniden eğitilir.
    X_train_final = pd.concat([X_train, X_validation])
    y_train_final = pd.concat([y_train, y_validation])
    final_pipeline = Pipeline(
        steps=[
            ("on_isleme", on_isleme_hatti(sayisal_sutunlar, kategorik_sutunlar)),
            ("model", modeller[en_iyi_model_adi]),
        ]
    )
    final_pipeline.fit(X_train_final, y_train_final)
    test_tahmini = final_pipeline.predict(X_test)
    test_metrikleri = metrikleri_hesapla(y_test, test_tahmini)

    print("\n" + "=" * 65)
    print("4. TEST SONUÇLARI")
    print("=" * 65)
    print("Confusion matrix ([[TN, FP], [FN, TP]]):")
    print(confusion_matrix(y_test, test_tahmini, labels=[0, 1]))
    for metrik_adi, deger in test_metrikleri.items():
        print(f"{metrik_adi:>9}: {deger:.4f}")

    if en_iyi_model_adi == "Logistic Regression":
        neden = (
            "Bu veri setinde Logistic Regression, validation setinde KNN'den daha yüksek "
            "F1-score elde etti. Veri ile churn arasındaki ilişkilerin nispeten basit "
            "olması bu sonuçta etkili olmuş olabilir."
        )
    else:
        neden = (
            "Bu veri setinde KNN, validation setinde Logistic Regression'dan daha yüksek "
            "F1-score elde etti. Benzer özelliklere sahip müşterilerin churn davranışlarının "
            "birbirine yakın olması bu sonuçta etkili olmuş olabilir."
        )
    print("\nKısa yorum:")
    print(
        f"Validation F1-score sonucuna göre {en_iyi_model_adi} daha iyi oldu. {neden}"
    )
    print("Sentetik veri kullanıldığı için sonuçlar gerçek müşteri davranışına genellenmemelidir.")


if __name__ == "__main__":
    main()
