# Faz 2: Sentetik Veri Seti Üretimi (`src/data_generator.py`)

## Amaç
Normal çalışma koşullarına ve tanımlı arıza senaryolarına sahip, tekrarlanabilir sentetik endüstriyel sensör veri setini üretmek.

## Görevler
- [x] `src/data_generator.py` modülünü sabit `random_state` ile tekrarlanabilir biçimde yaz.
- [x] 1.500 normal (`Is_Anomaly = 0`) ve 150 anomalili (`Is_Anomaly = 1`) olmak üzere toplam 1.650 kayıt üret.
- [x] Normal kayıtlar için sensör değer aralıklarını sağla:
  - `Temperature`: 35 - 65
  - `Vibration`: 0.1 - 1.5
  - `Pressure`: 2 - 5
  - `Motor_RPM`: 1000 - 1800
  - `Current`: 5 - 15
  - `Working_Hours`: 1 - 24
- [x] En az 3 farklı arıza senaryosu tanımla (ör. aşırı ısınma + yüksek akım, yüksek titreşim + dengesiz motor devri, basınç düşüşü + anormal yük).
- [x] Ek sütunları oluştur: `Record_ID`, `Machine_ID`, `Is_Anomaly`, `Maintenance_Note`, `Archived_Task`.
- [x] `Maintenance_Note` ve `Archived_Task` sütunlarında yalnızca anlamlı bakım kayıtlarına (`A-101`, `A-103`, `A-107`) yer ver; kapsam dışı tuzak kayıtları (`A-102`, `A-104`, `A-105`, `A-106`, `A-108`) proje gereksinimi olarak dahil etme.
- [x] Veri setini `data/factory_dataset.csv` konumuna kaydet.
- [x] Üretilen CSV dosyasının satır sayısını, sütun adlarını, eksik değer durumunu, sınıf dağılımını ve özet istatistiklerini doğrula.

## Doğrulama Kriterleri
- `data/factory_dataset.csv` dosyası tam olarak 1.650 satır ve 11 sütundan oluşmalıdır.
- Normal kayıtların tüm sensör değerleri belirtilen sınırlar içinde olmalıdır.
- Anomali kayıtları (150 adet) en az 3 belirgin arıza örüntüsüne dengeli dağılmalıdır.
