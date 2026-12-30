# Faz 4: Autoencoder Mimarisi (`src/model_builder.py`)

## Amaç
Belirlenen katman yapısına tam uyumlu Autoencoder mimarisini oluşturmak, parametre sayısını teorik olarak hesaplayıp doğrulamak ve eşit başlangıç ağırlıkları mekanizmasını hazırlamak.

## Görevler
- [x] `src/model_builder.py` modülünde Autoencoder modelini oluştur:
  - Giriş katmanı: 6 nöron
  - Encoder: `Dense(64, relu)` -> `Dense(32, relu)` -> `Dense(16, relu)`
  - Bottleneck: `Dense(3, relu)`
  - Decoder: `Dense(16, relu)` -> `Dense(32, relu)` -> `Dense(64, relu)`
  - Çıkış katmanı: `Dense(6, linear)`
- [x] Kapsam dışı/yanlış yapılandırma olan A-105 kaydını (çıkışta 2 nöron, Softmax, Categorical Crossentropy, 100 epoch) kesinlikle uygulama.
- [x] Her katmanın ağırlık ve bias parametre sayılarını matematiksel olarak hesapla ve toplam parametre sayısını `model.summary()` çıktısı ile birebir doğrula.
- [x] Farklı kayıp fonksiyonlarıyla eğitilecek modellerin birebir aynı başlangıç ağırlıklarını alabilmesi için ağırlık kopyalama/aktarma mekanizmasını ekle.

## Doğrulama Kriterleri
- Katman sayıları, nöron adetleri ve aktivasyon fonksiyonları tanımlanan mimariyle birebir örtüşmelidir.
- Matematiksel hesaplama sonucu ile `model.count_params()` / `model.summary()` toplam parametre sayısı (6.217) tam eşleşmelidir.
