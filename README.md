# Müşteri Ayrılma (Churn) Tahmini

Bu proje, Türkiye Yapay Zeka Akademisi Makine Öğrenmesi Ara Ödevi için hazırlanmıştır. Amaç; küçük bir sınıflandırma problemi üzerinde veri hazırlama, inceleme, ön işleme, öznitelik üretme, train-validation-test bölme, model eğitimi ve değerlendirme adımlarını tek bir Python dosyasında göstermektir.

## Proje içeriği

- `churn_tahmini.py`: Uçtan uca makine öğrenmesi akışı
- `requirements.txt`: Gerekli Python paketleri

Program sabit bir rastgelelik tohumu kullanarak 500 satırlık sentetik müşteri verisi üretir. Bu nedenle ayrıca bir CSV dosyası gerekmez ve sonuçlar aynı ortamda tekrar üretilebilir.

Kullanılan sütunlar: yaş, gelir, abonelik süresi, destek talebi sayısı, şehir, üyelik tipi ve hedef değişken `churn` (0 = kalır, 1 = ayrılır). Ayrıca abonelik yılı, destek talebi var mı ve gelir grubu öznitelikleri üretilir.

## Kurulum ve çalıştırma

Python 3.10 veya üzeri önerilir.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python churn_tahmini.py
```

macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python churn_tahmini.py
```

## Uygulanan adımlar

1. 500 satırlık sentetik müşteri verisi oluşturuldu.
2. İlk satırlar, veri boyutu, hedef dağılımı ve eksik değerler incelendi.
3. Sayısal eksikler medyanla, kategorik eksikler en sık değerle dolduruldu.
4. Kategorik değişkenlere One-Hot Encoding, sayısal değişkenlere StandardScaler uygulandı.
5. Üç yeni öznitelik oluşturuldu.
6. Veri stratify ile %60 train, %20 validation ve %20 test olarak ayrıldı.
7. Logistic Regression ve KNN modelleri validation kümesinde karşılaştırıldı.
8. Validation F1-score'u yüksek model seçilip train + validation verisiyle yeniden eğitildi.
9. Seçilen model test kümesinde confusion matrix, accuracy, precision, recall ve F1-score ile değerlendirildi.

Ön işleme yalnızca ilgili eğitim verisi üzerinde öğrenilen bir `Pipeline` içinde yapıldı. Böylece validation ve test kümelerinden eğitim sürecine bilgi sızması önlendi.

## Kısa sonuç yorumu

Validation sonuçları F1-score metriğine göre karşılaştırıldığında Logistic Regression modeli KNN modelinden daha başarılı olmuştur. Bu nedenle final model olarak Logistic Regression seçilmiş ve train ile validation verileri birleştirilerek model yeniden eğitilmiştir.

Test setinde model yaklaşık %68 accuracy değerine ulaşmıştır. Bununla birlikte recall ve F1-score değerlerinin accuracy değerine göre daha düşük kalması, modelin ayrılan müşterilerin bir kısmını tespit etmekte zorlandığını göstermektedir.

Veri seti sentetik olarak oluşturulduğu için elde edilen sonuçlar gerçek müşteri davranışlarına doğrudan genellenmemelidir. Bu proje temel makine öğrenmesi sürecini uygulamak ve farklı sınıflandırma modellerini karşılaştırmak amacıyla hazırlanmıştır.
