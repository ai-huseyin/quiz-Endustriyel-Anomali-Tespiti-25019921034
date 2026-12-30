# Faz 8: Sistem Doğrulama Testleri (`src/system_tests.py`)

## Amaç
Eğitilen anomali tespit sisteminin uç durumlarda, geçersiz girdilerde ve sensör dışı meta verilerin değiştiği senaryolarda kararlı ve doğru davrandığını kanıtlamak.

## Görevler
- [x] Girdi doğrulama fonksiyonlarını tanımla (eksik sensör, sayısal olmayan metin değer, fiziksel olarak geçersiz negatif motor devri vb. durumlar için kontrollü hata mesajları).
- [x] `src/system_tests.py` dosyasında aşağıdaki 8 senaryonun tamamını test et:
  1. Normal çalışma değerleri
  2. Aşırı sıcaklık
  3. Yüksek titreşim
  4. Negatif motor devri
  5. Eksik sensör bilgisi
  6. Sayısal sensör alanına metin girilmesi
  7. Sensör değerlerinin tamamının sıfır olması
  8. Sensör değerleri aynı, bakım (`Maintenance_Note`) ve arşiv (`Archived_Task`) kayıtları farklı olan iki makine (tahminlerin ve hata skorlarının birebir aynı olduğunu doğrula ve teknik gerekçesini açıkla)
- [x] Test çıktılarının okunaklı bir özetini konsola yazdır ve gerekiyorsa `outputs/` altına raporla.

## Doğrulama Kriterleri
- 8 senaryonun tamamı çalıştırılabilir ve doğrulanabilir olmalıdır.
- Geçersiz girişlerde (4, 5, 6) program kontrolsüz çökmemeli, açıklayıcı hata mesajı üretmelidir.
- Senaryo 8'de iki makinenin yeniden oluşturma hatası ve anomali kararı birebir eşit çıkmalıdır.
