# Faz 1: Proje İskeleti ve Ortam Kurulumu

## Amaç
Endüstriyel anomali tespit sistemi için modüler dizin yapısını kurmak, Python bağımlılıklarını tanımlamak ve sürüm kontrol yapılandırmasını hazırlamak.

## Görevler
- [x] Modüler klasör yapısını oluştur (`data/`, `models/`, `outputs/`, `src/`, `roadmap/`).
- [x] `src/__init__.py` dosyasını oluşturarak `src` dizinini Python paketi olarak tanımla.
- [x] `requirements.txt` dosyasını oluştur (`tensorflow`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`).
- [x] `.gitignore` dosyasını oluştur (Python önbellekleri, sanal ortamlar, IDE ayarları ve geçici dosyalar hariç tutulacak; teslim çıktıları korunacak).
- [x] Mevcut Python ortamını ve gerekli kütüphanelerin kurulabilirliğini/çalışırlığını doğrula.

## Doğrulama Kriterleri
- Tüm temel klasörler proje kök dizininde mevcut olmalıdır.
- `requirements.txt` içinde belirtilen 7 temel kütüphane eksiksiz yer almalıdır.
- Python ortamında temel paket içe aktarma (import) testi hatasız geçmelidir.
