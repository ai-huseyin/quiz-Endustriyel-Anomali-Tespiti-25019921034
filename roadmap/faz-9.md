# Faz 9: En İyi Modeli Kaydetme ve Tahmin Modülü (`predict.py`)

## Amaç
Doğrulama performansına göre en başarılı modeli seçip kalıcı olarak saklamak ve eğitimi tekrarlamadan çıkarım (inference) yapan bağımsız tahmin modülünü oluşturmak.

## Görevler
- [x] Doğrulama kümesindeki ortak yeniden oluşturma hatasına (MSE) göre en başarılı modeli seç.
- [x] Seçilen modeli `models/anomaly_model.keras` olarak kaydet.
- [x] Eğitim verisiyle fit edilmiş ölçeklendiriciyi `models/scaler.pkl` (veya `models/scaler.joblib`) olarak kaydet.
- [x] Anomali eşik değeri, seçilen model bilgileri, kullanılan sensör sütun sırası ve Huber `delta` (uygulanabilirse) gibi metadataları `config.json` dosyasında sakla.
- [x] Eğitimi tekrarlamadan `models/anomaly_model.keras`, scaler ve `config.json` dosyalarını yükleyip tekil/toplu tahmin yapan `predict.py` dosyasını oluştur.
- [x] Kaydetme öncesi ve yeniden yükleme sonrası aynı girdi üzerindeki yeniden oluşturma hatalarının ve anomali tahminlerinin birebir eşleştiğini doğrula.

## Doğrulama Kriterleri
- `models/anomaly_model.keras`, scaler dosyası ve `config.json` proje içinde eksiksiz bulunmalıdır.
- `predict.py` bağımsız çalıştırıldığında yeniden eğitim yapmadan tahmin üretebilmelidir.
- Kayıt öncesi ve yükleme sonrası tahmin farkı sayısal tolerans (`1e-6` altı) içinde sıfır olmalıdır.
