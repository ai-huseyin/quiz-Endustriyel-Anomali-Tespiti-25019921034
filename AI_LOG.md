# Yapay Zeka Destekli Geliştirme ve Doğrulama Günlüğü (AI_LOG)

Bu belge, endüstriyel anomali tespit sisteminin geliştirilmesi sırasında yapay zeka araçlarından alınan kod çıktılarında yapılan teknik düzenlemeleri, karşılaşılan sorunların çözümlerini, kapsam dışı tuzak kayıtların nasıl elendiğini ve uygulanan programatik doğrulama yöntemlerini kayıt altına alır.

## 1. Geliştirme Süreci ve Faz Bazlı İş Akışı

Proje, `roadmap/faz-1.md` ile `roadmap/faz-10.md` arasında tanımlanan 10 ardışık faz doğrultusunda modüler biçimde inşa edildi:

1. **Faz 1 (İskelet ve Ortam):** Dizin yapısı (`data/`, `models/`, `outputs/`, `src/`, `roadmap/`), `requirements.txt` ve `.gitignore` oluşturuldu; Python 3.12 sanal ortamında tüm bağımlılıklar doğrulandı.
2. **Faz 2 (Sentetik Veri Üretimi):** `src/data_generator.py` ile sabit `random_state = 42` kullanılarak 1.500 normal + 150 anomali (3 dengeli arıza senaryosu) içeren 1.650 satırlık `data/factory_dataset.csv` üretildi.
3. **Faz 3 (Veri Ön İşleme):** `src/preprocessing.py` ile 6 sayısal sensör seçildi, 5 meta veri/etiket sütunu dışlandı, normal veriler %70/%10/%20 bölündü ve `StandardScaler` yalnızca `X_train` üzerinde eğitildi.
4. **Faz 4 (Mimari):** `src/model_builder.py` ile 6 -> 64 -> 32 -> 16 -> 3 -> 16 -> 32 -> 64 -> 6 Autoencoder mimarisi, teorik parametre hesabı (6.217) ve ağırlık kopyalama mekanizması oluşturuldu.
5. **Faz 5 (Eğitim Deneyleri):** `src/train.py` ile MSE, MAE ve Huber (`delta = 1.0`) modelleri birebir aynı başlangıç ağırlıklarıyla 20 epoch boyunca eğitildi; kayıp grafikleri ve tarihçe kaydedildi.
6. **Faz 6, 7 ve 9 (Değerlendirme, Karşılaştırma ve Kalıcılık):** `src/evaluate.py` ile eşik değerleri yalnızca `X_val` 95. yüzdeliğinden çıkarıldı, `outputs/results.csv` ve Confusion Matrix görselleri üretildi; en düşük doğrulama MSE'ye sahip Model A (MSE) `models/anomaly_model.keras`, `models/scaler.pkl` ve `config.json` olarak kaydedildi; bağımsız çıkarım için `predict.py` geliştirildi.
7. **Faz 8 (Sistem Testleri):** `src/system_tests.py` ile 8 uç durum ve girdi doğrulama senaryosu çalıştırıldı.
8. **Faz 10 (Dokümantasyon):** Gerçek deney çıktılarıyla `README.md` ve `AI_LOG.md` tamamlandı.

## 2. Yapay Zeka Üretimi Kodlarda Yapılan Teknik Düzenlemeler

Yapay zeka tarafından üretilen ilk taslaklar doğrudan kabul edilmemiş, aşağıdaki kritik mühendislik noktalarında gözden geçirilip sertleştirilmiştir:

- **Adil başlangıç ağırlığı ve mini-batch sırası kontrolü (`src/model_builder.py`, `src/train.py`):** Yalnızca sabit seed vermek farklı katman oluşturma sıralarında ufak ağırlık kaymalarına yol açabildiğinden, önce tek bir referans şablon model oluşturulup `get_weights()` üzerinden bağımsız (`copy=True`) NumPy kopyaları alındı ve 3 modele `set_weights()` ile aktarıldı. Eğitim öncesinde `verify_identical_weights(..., atol=0.0)` kontrolü zorunlu hale getirildi ve her `model.fit()` çağrısından hemen önce tohum sabitlenerek üç modelin aynı mini-batch karıştırma sırasını görmesi sağlandı.
- **Veri sızıntısına karşı programatik koruma (`src/preprocessing.py`, `src/evaluate.py`):** Sadece yorum satırıyla yetinilmedi; `validate_preprocessed_data()` fonksiyonu `scaler.n_samples_seen_ == 1050` olduğunu, `scaler.mean_` ve `scaler.scale_` değerlerinin birebir `X_train_raw` istatistikleriyle örtüştüğünü, eğitim ve doğrulama kümelerinde sıfır anomali bulunduğunu ve üç kümenin `Record_ID` bazında ayrık (disjoint) olduğunu otomatik olarak denetleyecek şekilde yazıldı.
- **Girdi doğrulama sınır kuralları (`predict.py`):** Fiziksel geçerlilik kontrolleri yazılırken negatif değerler (`Motor_RPM < 0`, `Vibration < 0`, `Pressure < 0`, `Current < 0`, `Working_Hours < 0`) `SensorInputValidationError` ile engellenirken, tüm sensörlerin `0.0` olduğu uç durumun (Senaryo 7: sensör kopması / duruş) doğrulama hatasına takılmadan modele iletilip yüksek yeniden oluşturma hatasıyla anomali olarak tespit edilmesi sağlandı. Ayrıca Python'da `isinstance(True, int)` olduğu için `bool` tipindeki değerlerin sayısal kabul edilmesini önleyen açık tip kontrolü eklendi.
- **Meta veri izolasyonu (`predict.py`, `src/system_tests.py`):** `validate_sensor_record()` fonksiyonu yalnızca `config.json` içindeki `feature_columns` listesini okuyup sıraya dizer; `Record_ID`, `Machine_ID`, `Maintenance_Note` ve `Archived_Task` alanlarını bilinçli olarak yoksayar. Böylece Senaryo 8'deki iki farklı makine kaydı birebir aynı yeniden oluşturma hatasını üretir.
- **Kayıp grafiği ölçek okunabilirliği (`src/train.py`):** MSE, MAE ve Huber kayıp değerleri farklı sayısal aralıklarda olduğu için (`MSE ~ 0.04`, `MAE ~ 0.16`, `Huber ~ 0.02`), karşılaştırmalı grafik (`outputs/loss_curves_comparison.png`) tek eksene sıkıştırmak yerine ortak epoch eksenli üç yan yana alt grafik (1x3) olarak düzenlendi ve her model için ayrıca tekil grafik dosyası üretildi.

## 3. Karşılaşılan Sorunlar ve Çözümleri

- **NumPy / TensorFlow sürüm uyumluluğu:** Python 3.12 ortamında TensorFlow 2.22.1 ile uyumsuzluk yaşanmaması için `requirements.txt` içinde `numpy<2.5` kısıtı uygulandı ve sanal ortam içe aktarma testleriyle doğrulandı.
- **Windows PowerShell karakter kodlaması ve oneDNN uyarıları:** Konsol çıktılarındaki Türkçe karakterlerin bozulmaması için dosya yazımlarında açıkça `encoding="utf-8"` kullanıldı; test çalıştırmalarında `PYTHONIOENCODING=utf-8` ve kayan nokta yuvarlama tutarlılığı için `TF_ENABLE_ONEDNN_OPTS=0` ortam değişkenleri kullanıldı.
- **PowerShell dizin listeleme performansı:** Proje taraması sırasında `.venv` klasörünün alt dizinlerine inilmesi nedeniyle komut yavaşladı; tarama yalnızca proje kaynak dizinleriyle sınırlandırılarak temiz ve hızlı çıktı alındı.
- **Grafik başlık ve etiket yerleşimi:** Matplotlib / Seaborn görsellerinde başlık ve eksen etiketlerinin kesilmemesi için non-interactive `Agg` arka ucu, `dpi=150`, `fig.tight_layout()` ve `bbox_inches="tight"` ayarları uygulandı; üretilen görseller doğrudan açılarak okunabilirlikleri görsel olarak kontrol edildi.

## 4. Kapsam Dışı Tuzak Kayıtların Elenmesi

Fabrika arşivinde bulunan ve mevcut gözetimsiz Autoencoder anomali tespiti problemiyle uyumsuz olan tuzak kayıtlar sistematik biçimde ayrıştırıldı:

- **Veri üretim katmanı (`src/data_generator.py`):** Yalnızca proje kapsamındaki anlamlı bakım kodları (`A-101`, `A-103`, `A-107`) tanımlandı. Kapsam dışı tuzak kodları (`A-102`, `A-104`, `A-105`, `A-106`, `A-108`) `EXCLUDED_TRAP_TASKS` sabitine alınıp `validate_dataset()` içinde `Archived_Task` ve `Maintenance_Note` sütunlarında hiçbirinin geçmediği doğrulandı.
- **Mimari katmanı (`src/model_builder.py`):** Özellikle `A-105` kaydındaki yanlış yönlendirme (çıkış katmanında 2 nöron, Softmax aktivasyonu, Categorical Crossentropy kaybı, 100 epoch) reddedildi. `validate_architecture()` fonksiyonuna çıkış katmanının `Dense(6, linear)` olduğunu ve 2 nöron veya `softmax` içermediğini kontrol eden açık koruma kuralı eklendi.

## 5. Uygulanan Doğrulama Yöntemleri ve Kanıtlar

Sistemin tüm bileşenleri yalnızca görsel incelemeyle değil, tekrarlanabilir programatik kontrollerle doğrulandı:

1. **Veri Seti Doğrulaması (`python -m src.data_generator`):** 1.650 x 11 boyut, 0 eksik değer, 1.500 normal / 150 anomali dağılımı, normal sensör sınır uyumu ve tuzak kod yokluğu doğrulandı.
2. **Ön İşleme ve Sızıntı Doğrulaması (`python -m src.preprocessing`):** `X_train (1050, 6)`, `X_val (150, 6)` kümelerinde 0 anomali, `X_test (450, 6)` kümesinde 300 normal + 150 anomali, ayrık kümeler ve yalnızca `X_train` üzerinde fit edilmiş `StandardScaler` doğrulandı.
3. **Mimari ve Parametre Doğrulaması (`python -m src.model_builder`):** Teorik hesap (5.984 ağırlık + 233 bias = **6.217** parametre) ile `model.count_params()` birebir eşleşti; 3 modelin başlangıç ağırlık eşitliği (`atol = 0.0`) doğrulandı.
4. **Eğitim ve İterasyon Doğrulaması (`python -m src.train`):** Her model için `33` iterasyon/epoch, `660` iterasyon/model ve toplam `1.980` iterasyon kaydedildi; 4 kayıp grafiği ve `outputs/training_history.json` üretildi.
5. **Performans ve Yeniden Yükleme Doğrulaması (`python -m src.evaluate`):** Ortak MSE metriğiyle eşik değerleri yalnızca `X_val` 95. yüzdeliğinden çıkarıldı; `outputs/results.csv` ve 3 Confusion Matrix görseli üretildi. En iyi model olan Model A (MSE) (`val_recon_mse = 0.040306`, `F1 = 0.9615`) kaydedildikten sonra diskten geri yüklenip 450 test kaydında doğrulandı; maksimum mutlak MSE farkı `0.000e+00` (`< 1e-6`) ve tahmin eşitliği `True` bulundu.
6. **Bağımsız Çıkarım ve Sistem Doğrulaması (`python predict.py`, `python -m src.system_tests`):** Yeniden eğitim yapmadan çıkarım doğrulandı ve 8 sistem test senaryosunun tamamı (`8/8`) başarıyla geçti (`outputs/system_test_report.json`).
