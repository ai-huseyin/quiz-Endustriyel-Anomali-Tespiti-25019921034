# Faz 6: Anomali Tespiti ve Eşik Değeri (`src/evaluate.py`)

## Amaç
Üç model için doğrulama kümesi üzerinden adil ve ortak bir yeniden oluşturma hatası metriğiyle anomali eşik değerlerini belirlemek ve test kümesi tahminlerini üretmek.

## Görevler
- [x] `src/evaluate.py` modülünde her modelin doğrulama (`X_val`) verileri üzerindeki örnek bazlı yeniden oluşturma hatalarını ortak bir yöntemle (MSE) hesapla.
- [x] Her model için ayrı anomali eşik değerini (threshold), kendi doğrulama yeniden oluşturma hatalarının 95. yüzdelik (`95th percentile`) değeri olarak hesapla.
- [x] Test kümesinin (`X_test`) eşik değeri belirleme veya eğitim sürecinde kesinlikle kullanılmadığını garanti altına al.
- [x] Test kümesi üzerinde örnek bazlı yeniden oluşturma hatalarını hesapla ve ilgili modelin eşik değerine göre anomali tahminlerini (`1`: anomali, `0`: normal) üret.

## Doğrulama Kriterleri
- Üç modelin tamamı için yeniden oluşturma hatası aynı ortak formülle (MSE) hesaplanmalıdır.
- Her modelin eşik değeri yalnızca `X_val` hatalarının 95. yüzdeliğinden elde edilmelidir.
- Test tahminleri (`y_pred`) ile gerçek etiketler (`y_test`) boyut olarak (450 adet) birebir uyuşmalıdır.
