# Faz 5: Kayıp Fonksiyonu Deneyleri (`src/train.py`)

## Amaç
Aynı mimariye ve aynı başlangıç ağırlıklarına sahip üç bağımsız Autoencoder modelini farklı kayıp fonksiyonlarıyla adil koşullarda eğitmek ve eğitim süreçlerini kaydetmek.

## Görevler
- [x] `src/train.py` modülünde aynı mimariye ve birebir aynı başlangıç ağırlıklarına sahip 3 bağımsız model oluştur (ağırlık kopyalama + sabit seed doğrulaması ile):
  - Model A: MSE (`MeanSquaredError`)
  - Model B: MAE (`MeanAbsoluteError`)
  - Model C: Huber Loss (`Huber(delta=1.0)` - `delta` değeri açıkça tanımlanır ve kaydedilir)
- [x] Ortak hiperparametreleri uygula:
  - Optimizer: `Adam`
  - Learning rate: `0.001`
  - Epoch: `20`
  - Batch size: `32`
  - Veri: Aynı `X_train` (girdi ve hedef olarak) ve `X_val` (doğrulama girdisi ve hedefi olarak)
- [x] Eğitim öncesinde üç modelin başlangıç ağırlıklarının birebir eşit olduğunu programatik olarak doğrula.
- [x] Her modelin eğitim süresini, epoch bazlı eğitim/doğrulama kayıplarını ve iterasyon sayılarını kaydet.
- [x] Her model için ve karşılaştırmalı eğitim/doğrulama kayıp grafiklerini oluşturup `outputs/` klasörüne kaydet.

## Doğrulama Kriterleri
- Üç model aynı başlangıç ağırlıklarıyla ve tamamen aynı veri/hiperparametrelerle eğitilmiş olmalıdır.
- Eğitim süreleri, kayıp tarihçeleri ve grafikler `outputs/` altında eksiksiz üretilmelidir.
