# Faz 3: Veri Ön İşleme (`src/preprocessing.py`)

## Amaç
Veri setini Autoencoder eğitimine uygun hale getirmek, veri sızıntısını (data leakage) önleyecek şekilde bölmek ve ölçeklendirmek.

## Görevler
- [x] `src/preprocessing.py` modülünü oluştur ve `data/factory_dataset.csv` dosyasını oku.
- [x] Model için yalnızca 6 sayısal sensör sütununu seç (`Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`).
- [x] `Record_ID`, `Machine_ID`, `Is_Anomaly`, `Maintenance_Note`, `Archived_Task` sütunlarını model girdisi dışında bırak ve her birinin neden bırakıldığını kod yorumları ile çalışma loglarında açıkla.
- [x] Normal (`Is_Anomaly == 0`) ve anomalili (`Is_Anomaly == 1`) kayıtları ayır.
- [x] Normal kayıtları (1.500 adet) sabit `random_state` ile %70 eğitim (1.050), %10 doğrulama (150) ve %20 test (300) olarak böl.
- [x] Anomalili 150 kaydın tamamını yalnızca test kümesine ekle (toplam test kümesi: 300 normal + 150 anomali = 450 kayıt).
- [x] Ölçeklendiriciyi (Scaler) yalnızca `X_train` üzerinde `fit` et; `X_train`, `X_val` ve `X_test` kümelerini bu ölçeklendirici ile `transform` et.
- [x] Eğitimde modele verilen girdi (`X_train`) ve hedef (`X_train`) dizilerinin boyutlarını (`shape`) ekrana/loga yazdır.

## Doğrulama Kriterleri
- Eğitim (`1050, 6`) ve doğrulama (`150, 6`) kümelerinde hiç anomali kaydı bulunmamalıdır.
- Test kümesi (`450, 6`) 300 normal ve 150 anomali kaydı içermelidir.
- Ölçeklendirici kesinlikle doğrulama veya test verisi üzerinde `fit` edilmemelidir.
