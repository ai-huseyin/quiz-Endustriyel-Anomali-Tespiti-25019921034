"""Veri ön işleme ve veri sızıntısı önleme modülü (Faz 3).

Bu modül, `data/factory_dataset.csv` dosyasını okur; yalnızca 6 sayısal sensör
sütununu seçer, sensör dışı meta veri ve etiket sütunlarını gerekçeleriyle model
girdisi dışında bırakır, normal kayıtları sabit `random_state` ile %70/%10/%20
oranlarında bölüp anomalili kayıtların tamamını yalnızca test kümesine ekler ve
ölçeklendiriciyi (StandardScaler) kesinlikle yalnızca `X_train` üzerinde eğitir.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEFAULT_RANDOM_STATE: int = 42
DEFAULT_TRAIN_RATIO: float = 0.70
DEFAULT_VAL_RATIO: float = 0.10
DEFAULT_TEST_RATIO: float = 0.20

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH: Path = PROJECT_ROOT / "data" / "factory_dataset.csv"

# Model girdisi olarak kullanılacak 6 sayısal sensör özelliği
SENSOR_COLUMNS: list[str] = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
]

TARGET_COLUMN: str = "Is_Anomaly"

# Model girdisi dışında bırakılan sütunlar ve teknik gerekçeleri:
# - Record_ID       : Her gözlem için benzersiz kimlik numarasıdır (REC-0001 vb.).
#                     Fiziksel ölçüm taşımaz; modele verilmesi ezberlemeye yol açar.
# - Machine_ID      : Makineyi tanımlayan kategorik koddur (MCH-01 vb.). Anomali
#                     tespiti makine kimliğine değil sensör davranışına dayanmalıdır.
# - Is_Anomaly      : Hedef sınıflandırma etiketidir (0: normal, 1: anomali).
#                     Autoencoder yalnızca normal verilerle gözetimsiz eğitildiğinden
#                     girdi olarak verilmesi doğrudan veri sızıntısına (target leakage)
#                     yol açar; sadece bölme ve test değerlendirmesinde kullanılır.
# - Maintenance_Note: Serbest metin bakım açıklamasıdır. Sayısal sensör ölçümü
#                     değildir ve aynı sensör değerlerine sahip makinelerin tahminini
#                     etkilememelidir.
# - Archived_Task   : Arşivlenmiş bakım görev kodudur (A-101, A-103, A-107). İdari
#                     meta veridir; fiziksel makine durumunu doğrudan temsil etmez ve
#                     yeniden oluşturma hatasını değiştirmemelidir.
EXCLUDED_COLUMNS_REASONS: Dict[str, str] = {
    "Record_ID": (
        "Her satıra özgü yapay kayıt kimliğidir (ör. REC-0001); fiziksel sensör "
        "bilgisi taşımaz ve modelin gürültü/kimlik ezberlemesine neden olur."
    ),
    "Machine_ID": (
        "Kategorik makine tanımlayıcısıdır (ör. MCH-01); modelin makine adına değil "
        "yalnızca anlık sensör davranışına genellenmesi gerekir."
    ),
    "Is_Anomaly": (
        "Gerçek anomali etiketidir (0/1). Autoencoder yalnızca normal verilerle "
        "eğitildiği için girdi olarak kullanılması doğrudan hedef sızıntısına "
        "(target leakage) yol açar; yalnızca veri bölme ve test değerlendirmesinde kullanılır."
    ),
    "Maintenance_Note": (
        "Serbest metin formatında bakım açıklamasıdır; sayısal sensör ölçümü "
        "değildir ve aynı sensör değerlerine sahip makinelerin skorunu etkilememelidir."
    ),
    "Archived_Task": (
        "İdari arşiv bakım görev kodudur (A-101, A-103, A-107); fiziksel çalışma "
        "durumu ölçümü değildir ve anomali kararını değiştirmemelidir."
    ),
}


@dataclass
class PreprocessedData:
    """Ön işleme tamamlanmış eğitim, doğrulama ve test kümelerini taşır."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    X_train_raw: np.ndarray
    X_val_raw: np.ndarray
    X_test_raw: np.ndarray
    scaler: StandardScaler
    feature_columns: list[str]
    excluded_columns: Dict[str, str]
    train_record_ids: np.ndarray
    val_record_ids: np.ndarray
    test_record_ids: np.ndarray
    random_state: int


def load_dataset(csv_path: Path | str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Fabrika sensör veri setini CSV dosyasından okur ve zorunlu sütunları denetler."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Veri seti bulunamadı: {path}")

    df = pd.read_csv(path, encoding="utf-8")

    required_columns = set(SENSOR_COLUMNS) | set(EXCLUDED_COLUMNS_REASONS.keys())
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Veri setinde eksik sütun(lar) var: {sorted(missing_columns)}")

    if df[SENSOR_COLUMNS].isna().any().any():
        raise ValueError("Sensör sütunlarında eksik (NaN) değer tespit edildi.")

    return df


def select_sensor_features(df: pd.DataFrame) -> np.ndarray:
    """Sensör dışı tüm sütunları hariç tutarak yalnızca 6 sayısal sensör sütununu döner."""
    # Yalnızca tanımlı 6 sayısal sensör sütunu seçilir; Record_ID, Machine_ID,
    # Is_Anomaly, Maintenance_Note ve Archived_Task kesinlikle dahil edilmez.
    sensor_df = df[SENSOR_COLUMNS].copy()
    for col in SENSOR_COLUMNS:
        if not pd.api.types.is_numeric_dtype(sensor_df[col]):
            raise TypeError(f"Sensör sütunu sayısal değil: {col}")
    return sensor_df.to_numpy(dtype=np.float64)


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Normal kayıtları %70/%10/%20 böler ve anomalilerin tamamını yalnızca test kümesine ekler."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if not np.isclose(ratio_sum, 1.0, atol=1e-9):
        raise ValueError(
            f"Bölme oranlarının toplamı 1.0 olmalıdır, bulunan: {ratio_sum:.4f}"
        )

    normal_df = df[df[TARGET_COLUMN] == 0].copy().reset_index(drop=True)
    anomaly_df = df[df[TARGET_COLUMN] == 1].copy().reset_index(drop=True)

    n_normal = len(normal_df)
    n_train = int(round(n_normal * train_ratio))
    n_val = int(round(n_normal * val_ratio))
    n_test_normal = n_normal - n_train - n_val

    if n_train <= 0 or n_val <= 0 or n_test_normal <= 0:
        raise ValueError(
            f"Geçersiz bölme boyutları: train={n_train}, val={n_val}, test_normal={n_test_normal}"
        )

    # 1. adım: Normal kayıtları %70 eğitim ve %30 (doğrulama + test_normal) olarak ayır
    train_df, temp_normal_df = train_test_split(
        normal_df,
        train_size=n_train,
        random_state=random_state,
        shuffle=True,
    )

    # 2. adım: Kalan normal kayıtları %10 doğrulama ve %20 test_normal olarak ayır
    val_df, test_normal_df = train_test_split(
        temp_normal_df,
        train_size=n_val,
        random_state=random_state,
        shuffle=True,
    )

    # 3. adım: Tüm anomalili kayıtları yalnızca test kümesine ekle ve deterministik karıştır
    test_combined = pd.concat([test_normal_df, anomaly_df], ignore_index=True)
    rng = np.random.default_rng(random_state)
    shuffled_test_idx = rng.permutation(len(test_combined))
    test_df = test_combined.iloc[shuffled_test_idx].reset_index(drop=True)

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df,
    )


def scale_splits(
    X_train_raw: np.ndarray,
    X_val_raw: np.ndarray,
    X_test_raw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Ölçeklendiriciyi yalnızca X_train üzerinde fit edip tüm kümeleri dönüştürür.

    StandardScaler seçimi:
    - Autoencoder çıkış katmanı `linear` aktivasyon kullandığı için sınırsız z-skoru
      uzayında yeniden oluşturma doğaldır.
    - Eğitim verisini ortalama=0, standart sapma=1 ölçeğine getirerek MSE, MAE ve
      özellikle `delta=1.0` parametreli Huber Loss için tutarlı bir hata ölçeği sunar.
    """
    scaler = StandardScaler()

    # Veri sızıntısını (data leakage) önlemek için fit yalnızca X_train üzerinde çağrılır.
    scaler.fit(X_train_raw)

    X_train_scaled = scaler.transform(X_train_raw).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def validate_preprocessed_data(
    data: PreprocessedData,
    expected_train: int = 1050,
    expected_val: int = 150,
    expected_test_normal: int = 300,
    expected_test_anomaly: int = 150,
) -> dict:
    """Faz 3 doğrulama kriterlerini ve veri sızıntısı güvenliğini programatik olarak denetler."""
    n_features = len(SENSOR_COLUMNS)
    expected_test_total = expected_test_normal + expected_test_anomaly

    if data.X_train.shape != (expected_train, n_features):
        raise ValueError(
            f"Beklenen X_train boyutu {(expected_train, n_features)}, bulunan: {data.X_train.shape}"
        )
    if data.X_val.shape != (expected_val, n_features):
        raise ValueError(
            f"Beklenen X_val boyutu {(expected_val, n_features)}, bulunan: {data.X_val.shape}"
        )
    if data.X_test.shape != (expected_test_total, n_features):
        raise ValueError(
            f"Beklenen X_test boyutu {(expected_test_total, n_features)}, bulunan: {data.X_test.shape}"
        )

    # Eğitim ve doğrulama kümelerinde hiç anomali kaydı bulunmamalıdır
    train_anomalies = int(np.sum(data.y_train == 1))
    val_anomalies = int(np.sum(data.y_val == 1))
    if train_anomalies != 0:
        raise ValueError(f"Eğitim kümesinde {train_anomalies} adet anomali bulundu!")
    if val_anomalies != 0:
        raise ValueError(f"Doğrulama kümesinde {val_anomalies} adet anomali bulundu!")

    # Test kümesi tam olarak 300 normal ve 150 anomali içermelidir
    test_normals = int(np.sum(data.y_test == 0))
    test_anomalies = int(np.sum(data.y_test == 1))
    if test_normals != expected_test_normal or test_anomalies != expected_test_anomaly:
        raise ValueError(
            f"Test kümesi sınıf dağılımı hatalı. Beklenen: normal={expected_test_normal}, "
            f"anomali={expected_test_anomaly}; bulunan: normal={test_normals}, anomali={test_anomalies}"
        )

    # Kümeler arasında ortak/tekrarlı kayıt olmamalıdır
    train_ids = set(data.train_record_ids.tolist())
    val_ids = set(data.val_record_ids.tolist())
    test_ids = set(data.test_record_ids.tolist())
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise ValueError("Eğitim, doğrulama ve test kümeleri arasında ortak Record_ID tespit edildi!")

    # NaN veya sonsuz değer kontrolü
    for name, arr in (
        ("X_train", data.X_train),
        ("X_val", data.X_val),
        ("X_test", data.X_test),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} dizisinde sonlu olmayan (NaN/Inf) değerler bulundu!")

    # Ölçeklendiricinin yalnızca X_train üzerinde fit edildiğini doğrula
    if int(data.scaler.n_samples_seen_) != expected_train:
        raise ValueError(
            f"Scaler yalnızca X_train ({expected_train}) ile fit edilmeli, "
            f"görülen örnek sayısı: {data.scaler.n_samples_seen_}"
        )

    expected_mean = np.mean(data.X_train_raw, axis=0)
    expected_scale = np.std(data.X_train_raw, axis=0, ddof=0)
    if not np.allclose(data.scaler.mean_, expected_mean, rtol=1e-7, atol=1e-7):
        raise ValueError("Scaler ortalaması X_train ham verisiyle eşleşmiyor (veri sızıntısı şüphesi)!")
    if not np.allclose(data.scaler.scale_, expected_scale, rtol=1e-7, atol=1e-7):
        raise ValueError("Scaler standart sapması X_train ham verisiyle eşleşmiyor (veri sızıntısı şüphesi)!")

    return {
        "train_shape": data.X_train.shape,
        "val_shape": data.X_val.shape,
        "test_shape": data.X_test.shape,
        "train_anomalies": train_anomalies,
        "val_anomalies": val_anomalies,
        "test_normals": test_normals,
        "test_anomalies": test_anomalies,
        "scaler_n_samples_seen": int(data.scaler.n_samples_seen_),
        "disjoint_splits": True,
        "leakage_free_scaler": True,
    }


def print_preprocessing_summary(data: PreprocessedData, report: dict) -> None:
    """Ön işleme kararlarını, dışlanan sütunları ve dizi boyutlarını ekrana yazdırır."""
    print("=" * 78)
    print("FAZ 3 - VERİ ÖN İŞLEME VE VERİ SIZINTISI DOĞRULAMA RAPORU")
    print("=" * 78)
    print(f"Rastgelelik tohumu (random_state): {data.random_state}")
    print(f"Seçilen sensör sütunları (6 adet): {', '.join(data.feature_columns)}")
    print("-" * 78)
    print("Model Girdisi Dışında Bırakılan Sütunlar ve Gerekçeleri:")
    for col, reason in data.excluded_columns.items():
        print(f"  - {col:<17}: {reason}")
    print("-" * 78)
    print("Küme Boyutları ve Sınıf Dağılımı:")
    print(
        f"  Eğitim (Train)    : {report['train_shape']} | "
        f"Normal = {int(np.sum(data.y_train == 0))}, Anomali = {report['train_anomalies']}"
    )
    print(
        f"  Doğrulama (Val)   : {report['val_shape']}  | "
        f"Normal = {int(np.sum(data.y_val == 0))}, Anomali = {report['val_anomalies']}"
    )
    print(
        f"  Test              : {report['test_shape']}  | "
        f"Normal = {report['test_normals']}, Anomali = {report['test_anomalies']}"
    )
    print("-" * 78)
    print("Autoencoder Girdi ve Hedef Dizi Boyutları (Input == Target):")
    print(f"  Eğitim Girdisi (X_train)   : shape = {data.X_train.shape}, dtype = {data.X_train.dtype}")
    print(f"  Eğitim Hedefi  (X_train)   : shape = {data.X_train.shape}, dtype = {data.X_train.dtype}")
    print(f"  Doğrulama Girdisi (X_val)  : shape = {data.X_val.shape}, dtype = {data.X_val.dtype}")
    print(f"  Doğrulama Hedefi  (X_val)  : shape = {data.X_val.shape}, dtype = {data.X_val.dtype}")
    print(f"  Test Girdisi (X_test)      : shape = {data.X_test.shape}, dtype = {data.X_test.dtype}")
    print(f"  Test Etiketleri (y_test)   : shape = {data.y_test.shape}, dtype = {data.y_test.dtype}")
    print("-" * 78)
    print("Ölçeklendirici (StandardScaler) Veri Sızıntısı Kontrolü:")
    print(f"  Fit edilen örnek sayısı    : {report['scaler_n_samples_seen']} (yalnızca X_train)")
    print(f"  Ayrık kümeler (disjoint)   : {report['disjoint_splits']}")
    print(f"  Veri sızıntısı yok         : {report['leakage_free_scaler']}")
    print(
        f"  X_train ölçekli ort/std    : min_ort={data.X_train.mean(axis=0).min():.4f}, "
        f"max_ort={data.X_train.mean(axis=0).max():.4f}, "
        f"min_std={data.X_train.std(axis=0).min():.4f}, "
        f"max_std={data.X_train.std(axis=0).max():.4f}"
    )
    print(
        f"  X_val   ölçekli ort/std    : min_ort={data.X_val.mean(axis=0).min():.4f}, "
        f"max_ort={data.X_val.mean(axis=0).max():.4f}"
    )
    print(
        f"  X_test  ölçekli ort/std    : min_ort={data.X_test.mean(axis=0).min():.4f}, "
        f"max_ort={data.X_test.mean(axis=0).max():.4f}"
    )
    print("=" * 78)


def preprocess_dataset(
    csv_path: Path | str = DEFAULT_DATASET_PATH,
    random_state: int = DEFAULT_RANDOM_STATE,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    verbose: bool = True,
) -> PreprocessedData:
    """Tam veri ön işleme hattını çalıştırır, doğrular ve sonuçları döndürür."""
    df = load_dataset(csv_path)

    train_df, val_df, test_df = split_dataset(
        df=df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
    )

    X_train_raw = select_sensor_features(train_df)
    X_val_raw = select_sensor_features(val_df)
    X_test_raw = select_sensor_features(test_df)

    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int32)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.int32)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int32)

    X_train, X_val, X_test, scaler = scale_splits(X_train_raw, X_val_raw, X_test_raw)

    data = PreprocessedData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_test_raw=X_test_raw,
        scaler=scaler,
        feature_columns=list(SENSOR_COLUMNS),
        excluded_columns=dict(EXCLUDED_COLUMNS_REASONS),
        train_record_ids=train_df["Record_ID"].to_numpy(),
        val_record_ids=val_df["Record_ID"].to_numpy(),
        test_record_ids=test_df["Record_ID"].to_numpy(),
        random_state=random_state,
    )

    expected_normal = int((df[TARGET_COLUMN] == 0).sum())
    expected_anomaly = int((df[TARGET_COLUMN] == 1).sum())
    expected_train = int(round(expected_normal * train_ratio))
    expected_val = int(round(expected_normal * val_ratio))
    expected_test_normal = expected_normal - expected_train - expected_val

    report = validate_preprocessed_data(
        data=data,
        expected_train=expected_train,
        expected_val=expected_val,
        expected_test_normal=expected_test_normal,
        expected_test_anomaly=expected_anomaly,
    )

    if verbose:
        print_preprocessing_summary(data, report)

    return data


def main() -> None:
    """Komut satırından Faz 3 veri ön işleme hattını çalıştırır ve doğrular."""
    preprocess_dataset(
        csv_path=DEFAULT_DATASET_PATH,
        random_state=DEFAULT_RANDOM_STATE,
        verbose=True,
    )


if __name__ == "__main__":
    main()
