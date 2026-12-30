"""Sentetik endüstriyel sensör veri seti üretim modülü (Faz 2).

Bu modül, sabit bir rastgelelik tohumu (random_state) kullanarak tekrarlanabilir
biçimde 1.500 normal ve 150 anomalili (toplam 1.650) endüstriyel makine sensör
kaydı üretir, doğrulama kontrollerini çalıştırır ve CSV olarak kaydeder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

DEFAULT_RANDOM_STATE: int = 42
DEFAULT_N_NORMAL: int = 1500
DEFAULT_N_ANOMALY: int = 150

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH: Path = PROJECT_ROOT / "data" / "factory_dataset.csv"

SENSOR_COLUMNS: list[str] = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
]

METADATA_COLUMNS: list[str] = [
    "Record_ID",
    "Machine_ID",
    "Is_Anomaly",
    "Maintenance_Note",
    "Archived_Task",
]

DATASET_COLUMNS: list[str] = [
    "Record_ID",
    "Machine_ID",
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
    "Is_Anomaly",
    "Maintenance_Note",
    "Archived_Task",
]

# Normal çalışma koşulları için zorunlu sensör sınırları
NORMAL_SENSOR_BOUNDS: dict[str, tuple[float, float]] = {
    "Temperature": (35.0, 65.0),
    "Vibration": (0.1, 1.5),
    "Pressure": (2.0, 5.0),
    "Motor_RPM": (1000.0, 1800.0),
    "Current": (5.0, 15.0),
    "Working_Hours": (1.0, 24.0),
}

# Proje kapsamındaki anlamlı bakım kayıtları (kapsam dışı tuzak kayıtlar olan
# A-102, A-104, A-105, A-106 ve A-108 kasıtlı olarak dahil edilmemiştir).
VALID_ARCHIVED_TASKS: tuple[str, ...] = ("A-101", "A-103", "A-107")
EXCLUDED_TRAP_TASKS: tuple[str, ...] = ("A-102", "A-104", "A-105", "A-106", "A-108")

MAINTENANCE_NOTES_BY_TASK: dict[str, tuple[str, ...]] = {
    "A-101": (
        "A-101: Periyodik sıcaklık ve akım sensörü kalibrasyonu tamamlandı.",
        "A-101: Soğutma hattı ve termal koruma rutin kontrolü yapıldı.",
    ),
    "A-103": (
        "A-103: Rulman yağlama ve titreşim eksen hizalama bakımı uygulandı.",
        "A-103: Motor şaft balans ve mekanik bağlantı kontrolü gerçekleştirildi.",
    ),
    "A-107": (
        "A-107: Basınç hattı sızdırmazlık ve vana kontrolü tamamlandı.",
        "A-107: Pompa yük dengeleme ve basınç regülatörü bakımı yapıldı.",
    ),
}

MACHINE_IDS: tuple[str, ...] = tuple(f"MCH-{i:02d}" for i in range(1, 13))


def _clip_and_round(
    values: np.ndarray,
    low: float,
    high: float,
    decimals: int = 2,
) -> np.ndarray:
    """Değerleri alt/üst sınırlar içine kırpar ve yuvarlar."""
    clipped = np.clip(values, low, high)
    rounded = np.round(clipped, decimals)
    return np.clip(rounded, low, high)


def generate_normal_records(n_samples: int, rng: np.random.Generator) -> pd.DataFrame:
    """Normal çalışma rejimine uygun ilişkili sensör kayıtları üretir.

    Üç gizli fiziksel çalışma faktörü (makine yükü, çalışma süresi ve hat basıncı
    rejimi) ile küçük sensör gürültüsü birleştirilerek gerçekçi ve Autoencoder'ın
    3 nöronlu bottleneck katmanıyla öğrenilebilir bir normal dağılım oluşturulur.
    """
    load_factor = np.clip(rng.normal(loc=0.50, scale=0.18, size=n_samples), 0.02, 0.98)
    hours_factor = rng.uniform(0.0, 1.0, size=n_samples)
    pressure_factor = np.clip(rng.normal(loc=0.52, scale=0.18, size=n_samples), 0.02, 0.98)

    noise_temp = rng.normal(loc=0.0, scale=0.04, size=n_samples)
    noise_vib = rng.normal(loc=0.0, scale=0.05, size=n_samples)
    noise_pres = rng.normal(loc=0.0, scale=0.04, size=n_samples)
    noise_rpm = rng.normal(loc=0.0, scale=0.04, size=n_samples)
    noise_cur = rng.normal(loc=0.0, scale=0.04, size=n_samples)

    temp_norm = 0.55 * load_factor + 0.35 * hours_factor + 0.10 * 0.5 + noise_temp
    vib_norm = 0.65 * load_factor + 0.25 * hours_factor + 0.10 * 0.5 + noise_vib
    pres_norm = 0.80 * pressure_factor + 0.20 * load_factor + noise_pres
    rpm_norm = 0.90 * load_factor + 0.10 * 0.5 + noise_rpm
    cur_norm = 0.88 * load_factor + 0.12 * hours_factor + noise_cur

    temperature = _clip_and_round(
        35.0 + 30.0 * temp_norm,
        *NORMAL_SENSOR_BOUNDS["Temperature"],
    )
    vibration = _clip_and_round(
        0.1 + 1.4 * vib_norm,
        *NORMAL_SENSOR_BOUNDS["Vibration"],
    )
    pressure = _clip_and_round(
        2.0 + 3.0 * pres_norm,
        *NORMAL_SENSOR_BOUNDS["Pressure"],
    )
    motor_rpm = _clip_and_round(
        1000.0 + 800.0 * rpm_norm,
        *NORMAL_SENSOR_BOUNDS["Motor_RPM"],
    )
    current = _clip_and_round(
        5.0 + 10.0 * cur_norm,
        *NORMAL_SENSOR_BOUNDS["Current"],
    )
    working_hours = _clip_and_round(
        1.0 + 23.0 * hours_factor,
        *NORMAL_SENSOR_BOUNDS["Working_Hours"],
    )

    return pd.DataFrame(
        {
            "Temperature": temperature,
            "Vibration": vibration,
            "Pressure": pressure,
            "Motor_RPM": motor_rpm,
            "Current": current,
            "Working_Hours": working_hours,
            "Is_Anomaly": np.zeros(n_samples, dtype=int),
        }
    )


def generate_anomaly_records(
    n_samples: int,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """En az 3 dengeli arıza senaryosundan anomalili sensör kayıtları üretir.

    Senaryolar:
      1. Aşırı ısınma + yüksek akım (termal aşırı yük / soğutma arızası)
      2. Yüksek titreşim + dengesiz motor devri (rulman hasarı / şaft balanssızlığı)
      3. Basınç düşüşü + anormal yük (hidrolik kaçak / pompa zorlanması)
    """
    base_count = n_samples // 3
    remainder = n_samples % 3
    counts = [base_count + (1 if i < remainder else 0) for i in range(3)]
    n_overheat, n_vibration, n_pressure = counts

    # Senaryo 1: Aşırı ısınma + yüksek akım
    s1 = pd.DataFrame(
        {
            "Temperature": _clip_and_round(rng.uniform(78.0, 115.0, n_overheat), 78.0, 115.0),
            "Vibration": _clip_and_round(rng.uniform(0.90, 2.10, n_overheat), 0.90, 2.10),
            "Pressure": _clip_and_round(rng.uniform(2.50, 5.40, n_overheat), 2.50, 5.40),
            "Motor_RPM": _clip_and_round(rng.uniform(1450.0, 1980.0, n_overheat), 1450.0, 1980.0),
            "Current": _clip_and_round(rng.uniform(18.0, 28.0, n_overheat), 18.0, 28.0),
            "Working_Hours": _clip_and_round(rng.uniform(15.0, 24.0, n_overheat), 15.0, 24.0),
            "Is_Anomaly": np.ones(n_overheat, dtype=int),
        }
    )

    # Senaryo 2: Yüksek titreşim + dengesiz motor devri (düşük devir takılması veya aşırı devir)
    n_low_rpm = n_vibration // 2
    n_high_rpm = n_vibration - n_low_rpm
    unstable_rpm = np.concatenate(
        [
            rng.uniform(420.0, 820.0, n_low_rpm),
            rng.uniform(2020.0, 2550.0, n_high_rpm),
        ]
    )
    rng.shuffle(unstable_rpm)

    s2 = pd.DataFrame(
        {
            "Temperature": _clip_and_round(rng.uniform(56.0, 82.0, n_vibration), 56.0, 82.0),
            "Vibration": _clip_and_round(rng.uniform(2.40, 5.50, n_vibration), 2.40, 5.50),
            "Pressure": _clip_and_round(rng.uniform(2.10, 4.90, n_vibration), 2.10, 4.90),
            "Motor_RPM": _clip_and_round(unstable_rpm, 420.0, 2550.0),
            "Current": _clip_and_round(rng.uniform(10.5, 19.5, n_vibration), 10.5, 19.5),
            "Working_Hours": _clip_and_round(rng.uniform(6.0, 24.0, n_vibration), 6.0, 24.0),
            "Is_Anomaly": np.ones(n_vibration, dtype=int),
        }
    )

    # Senaryo 3: Basınç düşüşü + anormal yük (düşük basınç + yüksek telafi akımı ve düşük devir)
    s3 = pd.DataFrame(
        {
            "Temperature": _clip_and_round(rng.uniform(58.0, 86.0, n_pressure), 58.0, 86.0),
            "Vibration": _clip_and_round(rng.uniform(1.30, 2.70, n_pressure), 1.30, 2.70),
            "Pressure": _clip_and_round(rng.uniform(0.20, 1.30, n_pressure), 0.20, 1.30),
            "Motor_RPM": _clip_and_round(rng.uniform(600.0, 940.0, n_pressure), 600.0, 940.0),
            "Current": _clip_and_round(rng.uniform(17.5, 26.5, n_pressure), 17.5, 26.5),
            "Working_Hours": _clip_and_round(rng.uniform(4.0, 24.0, n_pressure), 4.0, 24.0),
            "Is_Anomaly": np.ones(n_pressure, dtype=int),
        }
    )

    anomalies_df = pd.concat([s1, s2, s3], ignore_index=True)
    scenario_counts = {
        "asiri_isinma_yuksek_akim": n_overheat,
        "yuksek_titresim_dengesiz_devir": n_vibration,
        "basinc_dususu_anormal_yuk": n_pressure,
    }
    return anomalies_df, scenario_counts


def generate_factory_dataset(
    n_normal: int = DEFAULT_N_NORMAL,
    n_anomaly: int = DEFAULT_N_ANOMALY,
    random_state: int = DEFAULT_RANDOM_STATE,
    output_path: Path | str | None = DEFAULT_OUTPUT_PATH,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Tam fabrika sensör veri setini üretir ve isteğe bağlı olarak CSV'ye kaydeder."""
    rng = np.random.default_rng(random_state)

    normal_df = generate_normal_records(n_normal, rng)
    anomaly_df, scenario_counts = generate_anomaly_records(n_anomaly, rng)

    combined = pd.concat([normal_df, anomaly_df], ignore_index=True)
    total_records = len(combined)

    # Normal ve anomali satırlarını deterministik biçimde karıştır
    shuffled_indices = rng.permutation(total_records)
    combined = combined.iloc[shuffled_indices].reset_index(drop=True)

    # Meta veri sütunlarını ekle (sensör dışı bilgiler; yalnızca geçerli bakım görevleri)
    archived_tasks = rng.choice(VALID_ARCHIVED_TASKS, size=total_records)
    maintenance_notes = [
        MAINTENANCE_NOTES_BY_TASK[task][int(rng.integers(0, len(MAINTENANCE_NOTES_BY_TASK[task])))]
        for task in archived_tasks
    ]
    machine_ids = rng.choice(MACHINE_IDS, size=total_records)
    record_ids = [f"REC-{idx:04d}" for idx in range(1, total_records + 1)]

    combined["Record_ID"] = record_ids
    combined["Machine_ID"] = machine_ids
    combined["Maintenance_Note"] = maintenance_notes
    combined["Archived_Task"] = archived_tasks

    # Sütun sırasını standartlaştır
    dataset = combined[DATASET_COLUMNS].copy()

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(out_path, index=False, encoding="utf-8")

    return dataset, scenario_counts


def validate_dataset(
    df: pd.DataFrame,
    expected_normal: int = DEFAULT_N_NORMAL,
    expected_anomaly: int = DEFAULT_N_ANOMALY,
) -> dict:
    """Üretilen veri setinin Faz 2 doğrulama kriterlerini sağladığını denetler."""
    expected_total = expected_normal + expected_anomaly

    if len(df) != expected_total:
        raise ValueError(f"Beklenen satır sayısı {expected_total}, bulunan: {len(df)}")

    if list(df.columns) != DATASET_COLUMNS:
        raise ValueError(
            f"Sütun listesi uyuşmuyor. Beklenen: {DATASET_COLUMNS}, bulunan: {list(df.columns)}"
        )

    missing_total = int(df.isna().sum().sum())
    if missing_total != 0:
        raise ValueError(f"Veri setinde {missing_total} adet eksik değer bulundu.")

    class_counts = df["Is_Anomaly"].value_counts().to_dict()
    if class_counts.get(0, 0) != expected_normal or class_counts.get(1, 0) != expected_anomaly:
        raise ValueError(
            f"Sınıf dağılımı beklenenle uyuşmuyor. Beklenen: 0->{expected_normal}, "
            f"1->{expected_anomaly}; bulunan: {class_counts}"
        )

    normal_subset = df[df["Is_Anomaly"] == 0]
    for sensor, (low, high) in NORMAL_SENSOR_BOUNDS.items():
        s_min = float(normal_subset[sensor].min())
        s_max = float(normal_subset[sensor].max())
        if s_min < low or s_max > high:
            raise ValueError(
                f"Normal kayıtların '{sensor}' değerleri sınır dışı: "
                f"[{s_min}, {s_max}] (beklenen: [{low}, {high}])"
            )

    observed_tasks = set(df["Archived_Task"].unique())
    if not observed_tasks.issubset(set(VALID_ARCHIVED_TASKS)):
        raise ValueError(f"Geçersiz Archived_Task kodu bulundu: {observed_tasks}")

    for trap_code in EXCLUDED_TRAP_TASKS:
        in_task = df["Archived_Task"].astype(str).str.contains(trap_code, regex=False).any()
        in_note = df["Maintenance_Note"].astype(str).str.contains(trap_code, regex=False).any()
        if in_task or in_note:
            raise ValueError(f"Kapsam dışı tuzak kayıt kodu veri setinde bulundu: {trap_code}")

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": missing_total,
        "class_counts": class_counts,
        "archived_task_counts": df["Archived_Task"].value_counts().sort_index().to_dict(),
    }


def print_dataset_summary(
    df: pd.DataFrame,
    scenario_counts: Dict[str, int],
    validation_report: dict,
    output_path: Path,
) -> None:
    """Üretilen veri setinin doğrulama sonuçlarını ve özet istatistiklerini yazdırır."""
    print("=" * 72)
    print("FAZ 2 - SENTETİK ENDÜSTRİYEL SENSÖR VERİ SETİ DOĞRULAMA RAPORU")
    print("=" * 72)
    print(f"Kayıt yolu          : {output_path}")
    print(f"Satır x Sütun       : {validation_report['rows']} x {validation_report['columns']}")
    print(f"Sütun adları        : {', '.join(df.columns)}")
    print(f"Toplam eksik değer  : {validation_report['missing_values']}")
    print(
        f"Sınıf dağılımı      : Normal (0) = {validation_report['class_counts'][0]}, "
        f"Anomali (1) = {validation_report['class_counts'][1]}"
    )
    print(f"Arıza senaryoları   : {scenario_counts}")
    print(f"Archived_Task sayısı: {validation_report['archived_task_counts']}")
    print("-" * 72)
    print("Normal Kayıtlar (Is_Anomaly == 0) Özet İstatistikleri:")
    normal_stats = df[df["Is_Anomaly"] == 0][SENSOR_COLUMNS].describe().loc[
        ["count", "mean", "std", "min", "max"]
    ]
    print(normal_stats.round(3).to_string())
    print("-" * 72)
    print("Anomali Kayıtları (Is_Anomaly == 1) Özet İstatistikleri:")
    anomaly_stats = df[df["Is_Anomaly"] == 1][SENSOR_COLUMNS].describe().loc[
        ["count", "mean", "std", "min", "max"]
    ]
    print(anomaly_stats.round(3).to_string())
    print("=" * 72)


def main() -> None:
    """Komut satırından veri setini üretir, CSV'den geri okuyup doğrular."""
    _, scenario_counts = generate_factory_dataset(
        n_normal=DEFAULT_N_NORMAL,
        n_anomaly=DEFAULT_N_ANOMALY,
        random_state=DEFAULT_RANDOM_STATE,
        output_path=DEFAULT_OUTPUT_PATH,
    )
    reloaded_df = pd.read_csv(DEFAULT_OUTPUT_PATH)
    report = validate_dataset(
        reloaded_df,
        expected_normal=DEFAULT_N_NORMAL,
        expected_anomaly=DEFAULT_N_ANOMALY,
    )
    print_dataset_summary(reloaded_df, scenario_counts, report, DEFAULT_OUTPUT_PATH)


if __name__ == "__main__":
    main()
