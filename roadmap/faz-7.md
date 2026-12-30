# Faz 7: Model Performans Analizi ve Karşılaştırma

## Amaç
Üç kayıp fonksiyonu deneyinin sınıflandırma ve yeniden oluşturma performanslarını nicel olarak karşılaştırmak, görselleştirmek ve raporlanabilir tablo haline getirmek.

## Görevler
- [x] Üç model için şu metrikleri hesapla:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
  - Yeniden oluşturma MSE (doğrulama ve test ayrımı net olacak şekilde)
  - Yeniden oluşturma MAE
  - Eğitim süresi (saniye)
  - Anomali eşik değeri (threshold)
- [x] Her model için ayrı Confusion Matrix görseli oluştur ve `outputs/` klasörüne kaydet.
- [x] Tüm modellerin metriklerini tek bir karşılaştırma tablosunda `outputs/results.csv` olarak kaydet.
- [x] Deney sonuçlarını konsol çıktısı üzerinden özetle ve tutarlılığını kontrol et.

## Doğrulama Kriterleri
- `outputs/results.csv` dosyası 3 modelin tüm zorunlu metrik sütunlarını eksiksiz içermelidir.
- `outputs/` klasöründe her 3 model için okunaklı Confusion Matrix görselleri yer almalıdır.
