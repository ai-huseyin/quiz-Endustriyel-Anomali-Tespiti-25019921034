# Endüstriyel Makine Sensör Verilerinde Autoencoder Tabanlı Anomali Tespiti

Bu proje, endüstriyel makinelerden alınan çok değişkenli sensör verileri üzerinde yalnızca normal çalışma kayıtlarıyla eğitilen gözetimsiz bir Autoencoder modeli aracılığıyla anomali tespiti gerçekleştiren, farklı kayıp fonksiyonlarını (MSE, MAE ve Huber Loss) kontrollü deney koşullarında karşılaştıran ve seçilen en başarılı modeli bağımsız çıkarım (`predict.py`) için paketleyen uçtan uca bir makine öğrenmesi sistemidir.

## 1. Proje Özeti

Endüstriyel üretim hatlarında arıza kayıtları normal çalışma kayıtlarına kıyasla nadirdir ve arıza örüntüleri önceden her zaman tam olarak bilinmez. Bu nedenle sistem, denetimli sınıflandırma yerine yeniden oluşturma hatası (reconstruction error) temelli gözetimsiz bir Autoencoder yaklaşımı kullanır:

- Yalnızca normal çalışma verileriyle eğitilen Autoencoder, 6 boyutlu sensör vektörünü 3 boyutlu darboğaz (bottleneck) uzayına sıkıştırıp tekrar 6 boyuta açar.
- Normal makine verileri düşük yeniden oluşturma hatasıyla yeniden üretilirken, normal çalışma dağılımından sapan arızalı durumlar belirgin biçimde yüksek yeniden oluşturma hatası üretir.
- Anomali karar eşiği, veri sızıntısını (data leakage) tamamen önlemek amacıyla yalnızca normal doğrulama kümesinin (`X_val`) örnek bazlı MSE hatalarının 95. yüzdeliğinden (95th percentile) hesaplanır.

## 2. Dizin Yapısı

```text
quiz-Endustriyel-Anomali-Tespiti-25019921034/
├── config.json                        # Seçilen en iyi modelin eşik, özellik sırası ve deney metadata bilgileri
├── predict.py                         # Yeniden eğitim yapmadan tekil/toplu çıkarım yapan bağımsız modül
├── requirements.txt                   # Proje Python bağımlılıkları
├── README.md                          # Proje dokümantasyonu ve değerlendirme soruları yanıtları
├── AI_LOG.md                          # Yapay zeka destekli geliştirme ve doğrulama günlüğü
├── data/
│   └── factory_dataset.csv            # 1.650 satır, 11 sütunlu sentetik endüstriyel sensör veri seti
├── models/
│   ├── anomaly_model.keras            # Doğrulama MSE'ye göre seçilen en iyi Autoencoder modeli (Model A - MSE)
│   └── scaler.pkl                     # Yalnızca X_train üzerinde fit edilmiş StandardScaler
├── outputs/
│   ├── results.csv                    # 3 modelin karşılaştırmalı performans metrikleri tablosu
│   ├── training_history.json          # Epoch bazlı eğitim/doğrulama kayıpları, süre ve iterasyon kayıtları
│   ├── system_test_report.json        # 8 sistem doğrulama senaryosunun detaylı sonuç raporu
│   ├── loss_curve_mse.png             # Model A (MSE) eğitim/doğrulama kayıp grafiği
│   ├── loss_curve_mae.png             # Model B (MAE) eğitim/doğrulama kayıp grafiği
│   ├── loss_curve_huber.png           # Model C (Huber) eğitim/doğrulama kayıp grafiği
│   ├── loss_curves_comparison.png     # Üç modelin karşılaştırmalı kayıp grafikleri
│   ├── confusion_matrix_mse.png       # Model A (MSE) Confusion Matrix görseli
│   ├── confusion_matrix_mae.png       # Model B (MAE) Confusion Matrix görseli
│   ├── confusion_matrix_huber.png     # Model C (Huber) Confusion Matrix görseli
│   └── experiment_models/             # Karşılaştırma deneylerindeki 3 eğitilmiş model dosyası
├── roadmap/
│   └── faz-1.md ... faz-10.md         # Faz bazlı uygulama planı ve doğrulama kontrol listeleri
└── src/
    ├── __init__.py                    # Paket tanımı
    ├── data_generator.py              # Faz 2: Sentetik sensör veri seti üretimi ve doğrulaması
    ├── preprocessing.py               # Faz 3: Özellik seçimi, veri bölme ve sızıntısız ölçeklendirme
    ├── model_builder.py               # Faz 4: Autoencoder mimarisi, parametre hesabı ve ağırlık kopyalama
    ├── train.py                       # Faz 5: Eşit başlangıç ağırlıklı 3 kayıp fonksiyonu deneyi
    ├── evaluate.py                    # Faz 6, 7, 9: Eşik belirleme, metrikler, grafikler ve en iyi model kaydı
    └── system_tests.py                # Faz 8: 8 zorunlu uç durum ve girdi doğrulama senaryosu
```

## 3. Kurulum

Proje Python 3.12 (TensorFlow 2.22.1 / Keras 3.16.0) ortamında doğrulanmıştır.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Temel bağımlılıklar (`requirements.txt`): `tensorflow`, `numpy<2.5`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`.

## 4. Çalıştırma Komutları

Tüm aşamalar proje kök dizininden sırasıyla ve bağımsız olarak çalıştırılabilir:

```powershell
# Faz 2: Sentetik veri setini üret ve doğrula
python -m src.data_generator

# Faz 3: Ön işleme ve veri sızıntısı kontrollerini çalıştır
python -m src.preprocessing

# Faz 4: Autoencoder mimarisini, 6.217 parametre hesabını ve ağırlık kopyalamayı doğrula
python -m src.model_builder

# Faz 5: MSE, MAE ve Huber (delta=1.0) modellerini eşit başlangıç ağırlıklarıyla eğit
python -m src.train

# Faz 6, 7 ve 9: Eşik değerlerini hesapla, sonuçları/grafikleri üret, en iyi modeli kaydet ve yeniden yüklemeyi doğrula
python -m src.evaluate

# Faz 8: 8 sistem doğrulama senaryosunu çalıştır
python -m src.system_tests

# Faz 9: Bağımsız tahmin modülünü yeniden eğitim yapmadan çalıştır
python predict.py
```

Tekil JSON kaydı veya toplu CSV dosyası ile doğrudan tahmin almak için:

```powershell
python predict.py --json "{\"Temperature\": 50.0, \"Vibration\": 0.75, \"Pressure\": 3.5, \"Motor_RPM\": 1400.0, \"Current\": 10.0, \"Working_Hours\": 12.0}"
python predict.py --csv data/factory_dataset.csv
```

## 5. Veri Seti ve Ön İşleme

- **Boyut:** 1.650 satır, 11 sütun (`data/factory_dataset.csv`), 0 eksik değer, `random_state = 42`.
- **Sınıf Dağılımı:** 1.500 normal (`Is_Anomaly = 0`) ve 150 anomalili (`Is_Anomaly = 1`).
- **Normal Sensör Sınırları:** `Temperature` [35, 65], `Vibration` [0.1, 1.5], `Pressure` [2, 5], `Motor_RPM` [1000, 1800], `Current` [5, 15], `Working_Hours` [1, 24].
- **Arıza Senaryoları (150 kayıt, 3 dengeli grup, her biri 50 kayıt):**
  1. Aşırı ısınma ve yüksek akım (`asiri_isinma_yuksek_akim`: 50)
  2. Yüksek titreşim ve dengesiz motor devri (`yuksek_titresim_dengesiz_devir`: 50)
  3. Basınç düşüşü ve anormal yük (`basinc_dususu_anormal_yuk`: 50)
- **Veri Bölme ve Sızıntı Koruması:**
  - `X_train`: `(1050, 6)` — yalnızca normal kayıtlar (%70). Autoencoder eğitiminde girdi ve hedef aynı `X_train` dizisidir.
  - `X_val`: `(150, 6)` — yalnızca normal kayıtlar (%10). Doğrulama ve 95. yüzdelik anomali eşiği hesabında kullanılır.
  - `X_test`: `(450, 6)` — 300 normal (%20) + 150 anomali. Eğitim, ölçeklendirme ve eşik hesabında kesinlikle kullanılmaz.
  - `StandardScaler` yalnızca `X_train` (1.050 örnek) üzerinde `fit` edilir; `X_train`, `X_val` ve `X_test` bu ölçeklendirici ile `transform` edilir.

## 6. Autoencoder Mimarisi ve Parametre Hesabı

Simetrik tam bağlantılı Autoencoder mimarisi `src/model_builder.py` içinde tanımlanmıştır. Kapsam dışı olan A-105 yapılandırması (2 çıkış nöronu, Softmax, Categorical Crossentropy, 100 epoch) kesinlikle uygulanmamıştır.

Her tam bağlantılı (`Dense`) katman için parametre sayısı `ağırlık = giriş * çıkış`, `bias = çıkış` ve `toplam = (giriş * çıkış) + çıkış` formülüyle hesaplanır:

| Katman Adı | Giriş -> Çıkış | Aktivasyon | Ağırlık Sayısı | Bias Sayısı | Toplam Parametre |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sensor_input` (InputLayer) | 6 -> 6 | - | 0 | 0 | 0 |
| `encoder_dense_1` (Dense) | 6 -> 64 | `relu` | 384 | 64 | 448 |
| `encoder_dense_2` (Dense) | 64 -> 32 | `relu` | 2.048 | 32 | 2.080 |
| `encoder_dense_3` (Dense) | 32 -> 16 | `relu` | 512 | 16 | 528 |
| `bottleneck` (Dense) | 16 -> 3 | `relu` | 48 | 3 | 51 |
| `decoder_dense_1` (Dense) | 3 -> 16 | `relu` | 48 | 16 | 64 |
| `decoder_dense_2` (Dense) | 16 -> 32 | `relu` | 512 | 32 | 544 |
| `decoder_dense_3` (Dense) | 32 -> 64 | `relu` | 2.048 | 64 | 2.112 |
| `reconstruction_output` (Dense) | 64 -> 6 | `linear` | 384 | 6 | 390 |
| **Toplam** | - | - | **5.984** | **233** | **6.217** |

Teorik toplam (**6.217** parametre), Keras `model.count_params()` ve `model.summary()` çıktılarıyla birebir eşleşmektedir.

## 7. Kayıp Fonksiyonu Deney Sonuçları

Üç bağımsız model (`Model A: MSE`, `Model B: MAE`, `Model C: Huber delta=1.0`), eğitim öncesinde programatik olarak doğrulanan birebir eşit başlangıç ağırlıkları (`atol = 0.0`) ve aynı hiperparametrelerle (`Adam`, `lr = 0.001`, `epochs = 20`, `batch_size = 32`, `random_state = 42`) eğitilmiştir. Tüm modellerin anomali eşiği ortak yeniden oluşturma MSE metriğinin `X_val` üzerindeki 95. yüzdeliği olarak belirlenmiştir.

### Karşılaştırma Tablosu (`outputs/results.csv`)

| Model | Kayıp Fonksiyonu | Accuracy | Precision | Recall | F1-Score | Val Recon MSE | Test Recon MSE | Val Recon MAE | Test Recon MAE | Eşik (p95 MSE) | Eğitim Süresi (sn) | TN / FP / FN / TP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A (MSE)** | `MeanSquaredError` | 0.9733 | 0.9259 | 1.0000 | 0.9615 | **0.040306** | 6.254814 | **0.148784** | 1.193548 | 0.111623 | 2.1522 | 288 / 12 / 0 / 150 |
| **Model B (MAE)** | `MeanAbsoluteError` | 0.9667 | 0.9091 | 1.0000 | 0.9524 | 0.046339 | 6.304349 | 0.158477 | 1.167135 | 0.115786 | 2.0455 | 285 / 15 / 0 / 150 |
| **Model C (Huber)** | `Huber (delta=1.0)` | 0.9733 | 0.9259 | 1.0000 | 0.9615 | 0.040891 | 6.218351 | 0.149635 | 1.185260 | 0.111945 | 2.0551 | 288 / 12 / 0 / 150 |

Not: Test kümesi 300 normal ve 150 anomali örneğinden oluştuğundan genel `Test Recon MSE` değeri iki alt grubun ağırlıklı ortalamasıdır. Örneğin Model A (MSE) için normal test kayıtlarının ortalama MSE'si `0.040311` iken anomali kayıtlarının ortalama MSE'si `18.683819` olarak ölçülmüştür; bu yüksek ayrışma tüm 150 anomalinin sıfır kaçırmayla (`FN = 0`, `Recall = 1.0000`) yakalanmasını sağlamıştır.

### En İyi Model Seçimi ve Yeniden Yükleme Doğrulaması

- Doğrulama kümesindeki ortak yeniden oluşturma hatası kriterine (`val_recon_mse`) göre **Model A (MSE)** en düşük doğrulama hatasını (`0.040306`) elde ederek seçilmiştir.
- Seçilen model `models/anomaly_model.keras`, ölçeklendirici `models/scaler.pkl` ve metadata/eşik bilgileri `config.json` dosyalarına kaydedilmiştir.
- Kayıt öncesi ve yeniden yükleme sonrası 450 test kaydı üzerindeki yeniden oluşturma MSE farkı `0.000e+00` (`< 1e-6`) ölçülmüş ve tüm tahminlerin birebir aynı olduğu doğrulanmıştır.

### Üretilen Görseller

- Karşılaştırmalı kayıp eğrileri: `outputs/loss_curves_comparison.png`
- Tekil kayıp eğrileri: `outputs/loss_curve_mse.png`, `outputs/loss_curve_mae.png`, `outputs/loss_curve_huber.png`
- Confusion Matrix görselleri: `outputs/confusion_matrix_mse.png`, `outputs/confusion_matrix_mae.png`, `outputs/confusion_matrix_huber.png`

## 8. Sistem Doğrulama Testleri (`src/system_tests.py`)

Kaydedilmiş sistem (`predict.py` + `models/anomaly_model.keras` + `models/scaler.pkl` + `config.json`), 8 zorunlu senaryonun tamamından **8/8 BAŞARILI** olarak geçmiştir (detaylar `outputs/system_test_report.json`):

| No | Senaryo | Beklenen Davranış | Gerçekleşen Çıktı | Sonuç |
| :---: | :--- | :--- | :--- | :---: |
| 1 | Normal çalışma değerleri | Normal (`MSE <= 0.111623`) | Normal (`MSE = 0.005712`) | GEÇTİ |
| 2 | Aşırı sıcaklık (`110.0 C`) | Anomali (`MSE > 0.111623`) | Anomali (`MSE = 20.984375`) | GEÇTİ |
| 3 | Yüksek titreşim (`4.80`) | Anomali (`MSE > 0.111623`) | Anomali (`MSE = 51.981656`) | GEÇTİ |
| 4 | Negatif motor devri (`-500.0`) | Kontrollü doğrulama hatası | `SensorInputValidationError` üretildi | GEÇTİ |
| 5 | Eksik sensör bilgisi (`Pressure` yok) | Kontrollü doğrulama hatası | `SensorInputValidationError` (`Pressure` eksik) | GEÇTİ |
| 6 | Sayısal alana metin girilmesi (`"yuksek_sicaklik"`) | Kontrollü doğrulama hatası | `SensorInputValidationError` (`Temperature` metin) | GEÇTİ |
| 7 | Tüm sensörlerin sıfır olması (`0.0`) | Anomali (`MSE > 0.111623`) | Anomali (`MSE = 9.184865`) | GEÇTİ |
| 8 | Aynı sensörler, farklı `Maintenance_Note` ve `Archived_Task` (2 makine) | Birebir eşit hata ve karar (`fark = 0.0`) | Her ikisi de Normal (`MSE = 0.005898`, `fark = 0.000e+00`) | GEÇTİ |

---

## 9. Değerlendirme Soruları ve Deneye Dayalı Yanıtlar

### 1. Autoencoder mimarisinde Bottleneck katmanının görevi nedir?

Bottleneck (darboğaz) katmanı, ağın en düşük boyutlu gizli temsilidir ve projemizde 6 boyutlu sensör girdisini 3 nörona (`Dense(3, relu)`) sıkıştırır. Temel görevleri şunlardır:

- **Birim fonksiyonu (identity mapping) ezberlemeyi engellemek:** Eğer gizli katmanlar giriş boyutundan büyük veya eşit kalsaydı ağ girdiyi doğrudan çıkışa kopyalayabilir ve anomali ile normal veri arasındaki farkı ayıramazdı. 6 -> 3 boyut indirgemesi, ağı yalnızca normal çalışma rejimini yöneten temel gizli fiziksel ilişkileri (örneğin yük, çalışma süresi ve basınç rejimi arasındaki korelasyonları) öğrenmeye zorlar.
- **Gürültü bastırma ve kompakt temsil:** Normal makine davranışının düşük boyutlu manifoldunu özetler. Bu manifold dışına çıkan arıza kayıtları 3 boyutlu darboğazdan geçerken bilgi kaybına uğrar, decoder tarafından doğru yeniden oluşturulamaz ve yüksek yeniden oluşturma hatasıyla anomali olarak yakalanır.

### 2. MSE, MAE ve Huber Loss arasındaki fark nedir?

Üç kayıp fonksiyonu da sürekli değerli yeniden oluşturma hatasını ($e = y - \hat{y}$) ölçer ancak büyük ve küçük hataları cezalandırma biçimleri farklıdır:

- **MSE (Mean Squared Error):** Hataların karesinin ortalamasını alır: $\text{MSE} = \frac{1}{n}\sum e_i^2$. Sıfır etrafında düzgün ve sürekli türevlenebilir bir gradyan ($2e_i$) sunar; büyük sapmaları karesel olarak ağır biçimde cezalandırır. Normal verinin temiz olduğu durumlarda hızlı ve hassas yakınsama sağlar, ancak eğitim verisinde aykırı değerler (outlier) varsa bunlara karşı hassastır.
- **MAE (Mean Absolute Error):** Hataların mutlak değerinin ortalamasını alır: $\text{MAE} = \frac{1}{n}\sum |e_i|$. Büyük hatalara doğrusal ceza uygular ve aykırı değerlere karşı dayanıklıdır. Buna karşılık gradyan büyüklüğü hata sıfıra yaklaştıkça küçülmediği ($\pm 1$) için optimum nokta civarında salınım yapabilir ve yakınsaması MSE'ye kıyasla daha pürüzlü olabilir.
- **Huber Loss (`delta = 1.0`):** MSE ile MAE'nin parçalı birleşimidir. $|e_i| \le \delta$ aralığında karesel ($\frac{1}{2}e_i^2$), $|e_i| > \delta$ aralığında doğrusal ($\delta(|e_i| - \frac{1}{2}\delta)$) davranır. Bu sayede küçük hatalarda MSE gibi pürüzsüz gradyan ve kararlı yakınsama sağlarken, büyük sapmalarda MAE gibi aykırı değerlerin gradyanı patlatmasını önler.

### 3. Hangi kayıp fonksiyonu deneyimizde daha başarılı olmuştur?

Doğrulama kümesindeki ortak yeniden oluşturma hatası metriğine (`val_recon_mse`) göre **Model A (MSE)** en başarılı model olmuştur:

- **Model A (MSE):** `val_recon_mse = 0.040306`, `val_recon_mae = 0.148784`, `Accuracy = 0.9733`, `Precision = 0.9259`, `Recall = 1.0000`, `F1-Score = 0.9615` (`TN = 288, FP = 12, FN = 0, TP = 150`).
- **Model C (Huber, delta = 1.0):** `val_recon_mse = 0.040891`, `val_recon_mae = 0.149635`, `Accuracy = 0.9733`, `Precision = 0.9259`, `Recall = 1.0000`, `F1-Score = 0.9615` (`TN = 288, FP = 12, FN = 0, TP = 150`).
- **Model B (MAE):** `val_recon_mse = 0.046339`, `val_recon_mae = 0.158477`, `Accuracy = 0.9667`, `Precision = 0.9091`, `Recall = 1.0000`, `F1-Score = 0.9524` (`TN = 285, FP = 15, FN = 0, TP = 150`).

Model A (MSE) ve Model C (Huber), test sınıflandırma metriklerinde aynı en yüksek F1-Score (`0.9615`) ve Accuracy (`0.9733`) değerlerine ulaşmış; ancak eğitim verisi temiz normal kayıtlardan oluştuğu ve standartlaştırılmış hataların çoğu `|e| <= 1.0` bölgesinde kaldığı için doğrudan L2 hatasını optimize eden **MSE**, en düşük doğrulama yeniden oluşturma MSE (`0.040306`) ve MAE (`0.148784`) değerlerini vererek nihai model olarak seçilmiştir. Model B (MAE) ise sıfır çevresindeki sabit gradyan yapısı nedeniyle hem daha yüksek yeniden oluşturma hatası hem de daha fazla yanlış pozitif (`FP = 15`) üretmiştir.

### 4. Üç modelin toplam iterasyon sayısı kaçtır?

Eğitim kümesi `X_train` toplam **1.050** örnekten oluşmaktadır ve ortak mini-batch boyutu `batch_size = 32`, epoch sayısı `epochs = 20` olarak ayarlanmıştır:

- **1 epoch içindeki iterasyon (adım) sayısı:** $\lceil 1050 / 32 \rceil = \lceil 32.8125 \rceil = 33$ iterasyon/epoch (32 adet 32'lik tam batch + 1 adet 26 örneklik son batch).
- **Tek bir modelin toplam iterasyon sayısı (20 epoch):** $33 \times 20 = 660$ iterasyon.
- **Üç modelin (MSE, MAE, Huber) toplam iterasyon sayısı:** $660 \times 3 = \mathbf{1.980}$ iterasyon.

Bu değerler `outputs/training_history.json` dosyasında `steps_per_epoch = 33`, `iterations_per_model = 660` ve `total_iterations_all_three_models = 1980` olarak programatik biçimde doğrulanmıştır.

### 5. Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?

Veri setindeki 11 sütundan yalnızca 6 sayısal sensör ölçümü (`Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`) modele verilmiş; aşağıdaki **5 sütun** model girdisi dışında bırakılmıştır:

1. **`Record_ID`:** Her satıra özgü yapay kayıt kimliğidir (`REC-0001` vb.). Fiziksel bir makine ölçümü taşımaz; modele verilmesi kimlik ezberlemeye yol açar.
2. **`Machine_ID`:** Kategorik makine tanımlayıcısıdır (`MCH-01` vb.). Anomali tespit modeli makine adına değil, makinenin anlık fiziksel sensör davranışına göre karar vermelidir.
3. **`Is_Anomaly`:** Gerçek anomali sınıf etiketidir (`0`: normal, `1`: anomali). Autoencoder yalnızca normal verilerle gözetimsiz eğitildiğinden bu sütunun girdi olarak verilmesi doğrudan hedef sızıntısına (target leakage) neden olur; sütun yalnızca veri bölme ve test metriklerinin hesaplanmasında kullanılır.
4. **`Maintenance_Note`:** Serbest metin formatında bakım açıklamasıdır. Sayısal sensör ölçümü değildir ve aynı sensör okumalarına sahip iki makinenin yeniden oluşturma hatasını değiştirmemelidir.
5. **`Archived_Task`:** İdari bakım görev kodudur (`A-101`, `A-103`, `A-107`). Fiziksel çalışma durumunu doğrudan ölçmez; anomali tahmininden bağımsız tutulmalıdır (Senaryo 8 ile bu bağımsızlık `fark = 0.000e+00` olarak kanıtlanmıştır).

### 6. Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir?

Fabrika arşivinde yer alan bakım/görev kayıtları incelendiğinde yalnızca normal operasyonel bakım bağlamıyla uyumlu **`A-101`**, **`A-103`** ve **`A-107`** kodları veri setindeki idari meta veri alanlarında yer almış; kapsam dışı ve proje mimarisiyle çelişen **`A-102`**, **`A-104`**, **`A-105`**, **`A-106`** ve **`A-108`** kayıtları proje kapsamı dışında bırakılmıştır.

Özellikle **`A-105`** kaydındaki teknik gereksinimler (çıkış katmanında **2 nöron**, **Softmax** aktivasyon fonksiyonu, **Categorical Crossentropy** kayıp fonksiyonu ve **100 epoch** eğitim) bu projeye doğrudan aykırıdır:

- Projemiz iki sınıflı denetimli sınıflandırma (supervised classification) değil, yalnızca normal kayıtlarla eğitilen gözetimsiz **Autoencoder yeniden oluşturma** problemidir.
- Autoencoder çıkış katmanı girişle aynı boyutta (**6 nöron**) ve sürekli ölçeklenmiş sensör değerlerini geri üretebilecek **linear** aktivasyonla tanımlanmalıdır; 2 nöronlu Softmax çıkışı sensör vektörünü yeniden oluşturamaz.
- Kayıp fonksiyonları sınıflandırma için Categorical Crossentropy değil, sürekli yeniden oluşturma hataları için **MSE**, **MAE** ve **Huber Loss** olmalıdır.
- Deney protokolümüz sabit **20 epoch** (batch size 32, Adam lr=0.001) ile tanımlanmıştır; 100 epoch kuralı kapsam dışıdır.

`src/data_generator.py` dosyası tuzak kodların (`A-102`, `A-104`, `A-105`, `A-106`, `A-108`) veri setinde bulunmadığını, `src/model_builder.py` dosyası ise çıkış katmanının 2 nöron veya Softmax olmadığını programatik olarak doğrular.

### 7. Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir?

Sistemde bir gözlem `reconstruction_error > threshold` koşulu sağlandığında anomali (`1`), aksi halde normal (`0`) olarak sınıflandırılır. Anomali eşik değeri (örneğin 95. yüzdelikten 99. yüzdeliğe veya daha yukarı) yükseltildiğinde şu değişimler gerçekleşir:

- **Yanlış Pozitifler (False Positive - FP) azalır, Precision artar:** Normal çalışma verilerinin doğal kuyruk bölgesindeki yüksek hatalı örnekler artık eşiği aşamaz; böylece gereksiz bakım/arıza alarmları azalır. Deneyimizde 95. yüzdelik eşiğinde (`0.111623`) Model A için `FP = 12` ve `Precision = 0.9259` ölçülmüştür; eşik yükseltildikçe `FP` sayısı düşer ve `Precision` `1.0`'a yaklaşır.
- **Yanlış Negatif (False Negative - FN) riski artar, Recall düşebilir:** Eşik aşırı yükseltildiğinde özellikle başlangıç aşamasındaki veya hafif sapmalı gerçek arızalar eşiğin altında kalabilir; bu durum gerçek arızaların kaçırılmasına (`FN` artışı) ve `Recall` değerinin düşmesine yol açar.
- **Endüstriyel denge (Trade-off):** Kestirimci bakımda yüksek eşik "daha az yanlış alarm, ancak arıza kaçırma riski yüksek" bir çalışma noktası oluşturur; düşük eşik ise "yüksek yakalama duyarlılığı (Recall), ancak daha fazla yanlış alarm" anlamına gelir. Bu nedenle eşik değeri, sahadaki yanlış alarm maliyeti ile plansız duruş/arıza maliyeti arasındaki dengeye göre doğrulama kümesi üzerinden belirlenmelidir.
