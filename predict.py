"""Eğitimi tekrarlamadan tekil ve toplu anomali tahmini yapan çıkarım modülü (Faz 9).

Bu modül:
- `models/anomaly_model.keras`, `models/scaler.pkl` ve `config.json` dosyalarını
  diskten yükleyerek yeniden eğitim yapmadan anomali tespiti gerçekleştirir.
- Sensör girdilerini fiziksel ve veri tipi kurallarına göre doğrular (eksik sensör,
  metin/sayısal olmayan giriş, negatif motor devri vb. durumlarda kontrollü
  `SensorInputValidationError` üretir).
- Sensör dışı meta veri alanlarını (`Record_ID`, `Machine_ID`, `Maintenance_Note`,
  `Archived_Task`, `Is_Anomaly`) kasıtlı olarak yoksayarak yalnızca 6 sayısal
  sensör değerini modele iletir.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

PROJECT_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config.json"

DEFAULT_FEATURE_COLUMNS: Tuple[str, ...] = (
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
)

# Fiziksel olarak negatif olamayacak sensörler (0 değeri uç durum testi için geçerlidir)
NON_NEGATIVE_SENSORS: Tuple[str, ...] = (
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
)

ABSOLUTE_ZERO_C: float = -273.15


class SensorInputValidationError(ValueError):
    """Geçersiz, eksik veya fiziksel olarak imkansız sensör girdileri için özel hata."""


def validate_sensor_record(
    record: Mapping[str, Any],
    feature_columns: Sequence[str] = DEFAULT_FEATURE_COLUMNS,
) -> Tuple[np.ndarray, Dict[str, float], List[str]]:
    """Tek bir sensör kaydını doğrular ve 6 elemanlı sayısal vektöre dönüştürür.

    Kurallar:
    - Tüm 6 zorunlu sensör alanı mevcut ve boş/NaN olmamalıdır.
    - Tüm sensör değerleri gerçek sayı (bool değil, metin değil, sonlu) olmalıdır.
    - `Motor_RPM`, `Vibration`, `Pressure`, `Current` ve `Working_Hours` negatif
      olamaz (0 değeri geçerlidir ve uç durum olarak değerlendirilebilir).
    - `Temperature` mutlak sıfırın (-273.15 C) altında olamaz.
    - Sensör dışı meta veri anahtarları (`Maintenance_Note`, `Archived_Task` vb.)
      tahmin hesabına dahil edilmez ve yalnızca bilgi amaçlı listelenir.
    """
    if not isinstance(record, Mapping):
        raise SensorInputValidationError(
            f"Sensör girdisi sözlük (mapping) formatında olmalıdır; alınan tip: {type(record).__name__}"
        )

    # 1. Eksik sensör alanı kontrolü
    missing_fields = [
        col
        for col in feature_columns
        if col not in record or record[col] is None or (isinstance(record[col], str) and record[col].strip() == "")
    ]
    if missing_fields:
        raise SensorInputValidationError(
            f"Eksik sensör bilgisi tespit edildi. Zorunlu alan(lar) eksik veya boş: "
            f"{', '.join(missing_fields)}"
        )

    parsed_values: Dict[str, float] = {}
    ordered_vector: List[float] = []

    # 2. Sayısal tip ve fiziksel geçerlilik kontrolleri
    for col in feature_columns:
        raw_val = record[col]

        if isinstance(raw_val, bool):
            raise SensorInputValidationError(
                f"Geçersiz veri tipi: '{col}' sensör alanı için mantıksal (bool) değer "
                f"yerine sayısal bir değer girilmelidir (alınan: {raw_val!r})."
            )

        if isinstance(raw_val, str):
            raise SensorInputValidationError(
                f"Sayısal olmayan metin girişi: '{col}' sensör alanı sayısal olmalıdır, "
                f"metin değer kabul edilmez (alınan: {raw_val!r})."
            )

        try:
            numeric_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise SensorInputValidationError(
                f"Geçersiz sayısal değer: '{col}' sensör alanı sayıya dönüştürülemedi "
                f"(alınan: {raw_val!r})."
            ) from exc

        if not math.isfinite(numeric_val):
            raise SensorInputValidationError(
                f"Sonlu olmayan değer: '{col}' sensör alanı NaN veya sonsuz (Inf) olamaz "
                f"(alınan: {raw_val!r})."
            )

        if col in NON_NEGATIVE_SENSORS and numeric_val < 0.0:
            raise SensorInputValidationError(
                f"Fiziksel olarak geçersiz değer: '{col}' negatif olamaz "
                f"(alınan: {numeric_val})."
            )

        if col == "Temperature" and numeric_val < ABSOLUTE_ZERO_C:
            raise SensorInputValidationError(
                f"Fiziksel olarak geçersiz değer: 'Temperature' mutlak sıfırın "
                f"({ABSOLUTE_ZERO_C} C) altında olamaz (alınan: {numeric_val})."
            )

        parsed_values[col] = numeric_val
        ordered_vector.append(numeric_val)

    feature_set = set(feature_columns)
    ignored_metadata = sorted(k for k in record.keys() if k not in feature_set)

    return np.asarray(ordered_vector, dtype=np.float64), parsed_values, ignored_metadata


class AnomalyPredictor:
    """Kaydedilmiş Autoencoder modeli, scaler ve config.json ile çıkarım motoru."""

    def __init__(
        self,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        model_path: Path | str | None = None,
        scaler_path: Path | str | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Yapılandırma dosyası bulunamadı: {self.config_path}. "
                "Önce eğitim ve değerlendirme adımlarını çalıştırın."
            )

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = json.load(f)

        resolved_model_path = (
            Path(model_path)
            if model_path is not None
            else PROJECT_ROOT / self.config["model_path"]
        )
        resolved_scaler_path = (
            Path(scaler_path)
            if scaler_path is not None
            else PROJECT_ROOT / self.config["scaler_path"]
        )

        if not resolved_model_path.exists():
            raise FileNotFoundError(f"Model dosyası bulunamadı: {resolved_model_path}")
        if not resolved_scaler_path.exists():
            raise FileNotFoundError(f"Scaler dosyası bulunamadı: {resolved_scaler_path}")

        self.model_path = resolved_model_path
        self.scaler_path = resolved_scaler_path
        self.feature_columns: List[str] = list(self.config["feature_columns"])
        self.threshold: float = float(self.config["threshold"])
        self.model_label: str = str(self.config["selected_model_label"])

        # Yeniden eğitim yapmadan kalıcı model ve ölçeklendiriciyi yükle
        self.model: keras.Model = keras.models.load_model(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

    def _score_matrix(self, X_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Doğrulanmış (N, 6) ham sensör matrisini ölçekler ve MSE hatası üretir."""
        X_scaled = self.scaler.transform(X_raw).astype(np.float32)
        reconstructed = self.model.predict(X_scaled, verbose=0)
        mse_errors = np.mean(
            np.square(X_scaled.astype(np.float64) - reconstructed.astype(np.float64)),
            axis=1,
        )
        predictions = (mse_errors > self.threshold).astype(np.int32)
        return mse_errors, predictions

    def predict_single(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        """Tek bir sensör kaydı için anomali tahmini ve yeniden oluşturma hatasını döner."""
        vec, parsed_values, ignored_metadata = validate_sensor_record(
            record,
            feature_columns=self.feature_columns,
        )
        mse_errors, predictions = self._score_matrix(vec.reshape(1, -1))
        error_val = float(mse_errors[0])
        pred_val = int(predictions[0])

        return {
            "is_anomaly": pred_val,
            "label": "Anomali" if pred_val == 1 else "Normal",
            "reconstruction_error": error_val,
            "threshold": self.threshold,
            "model_label": self.model_label,
            "sensor_values": parsed_values,
            "ignored_metadata_fields": ignored_metadata,
        }

    def predict_batch(
        self,
        records: Sequence[Mapping[str, Any]] | pd.DataFrame,
    ) -> List[Dict[str, Any]]:
        """Birden fazla sensör kaydı (liste veya DataFrame) için toplu tahmin üretir."""
        if isinstance(records, pd.DataFrame):
            record_list: List[Dict[str, Any]] = records.to_dict(orient="records")
        else:
            record_list = list(records)

        if not record_list:
            raise SensorInputValidationError("Toplu tahmin için en az bir kayıt verilmelidir.")

        vectors: List[np.ndarray] = []
        parsed_list: List[Dict[str, float]] = []
        ignored_list: List[List[str]] = []

        for idx, rec in enumerate(record_list):
            try:
                vec, parsed, ignored = validate_sensor_record(
                    rec,
                    feature_columns=self.feature_columns,
                )
            except SensorInputValidationError as exc:
                raise SensorInputValidationError(f"Kayıt #{idx}: {exc}") from exc
            vectors.append(vec)
            parsed_list.append(parsed)
            ignored_list.append(ignored)

        X_raw = np.vstack(vectors)
        mse_errors, predictions = self._score_matrix(X_raw)

        results: List[Dict[str, Any]] = []
        for idx in range(len(record_list)):
            error_val = float(mse_errors[idx])
            pred_val = int(predictions[idx])
            results.append(
                {
                    "index": idx,
                    "is_anomaly": pred_val,
                    "label": "Anomali" if pred_val == 1 else "Normal",
                    "reconstruction_error": error_val,
                    "threshold": self.threshold,
                    "model_label": self.model_label,
                    "sensor_values": parsed_list[idx],
                    "ignored_metadata_fields": ignored_list[idx],
                }
            )
        return results


def _run_demo(predictor: AnomalyPredictor) -> None:
    """Örnek normal ve anomalili kayıtlarla bağımsız çıkarım doğrulaması yapar."""
    demo_records = [
        (
            "Örnek 1 - Normal Çalışma",
            {
                "Temperature": 50.0,
                "Vibration": 0.75,
                "Pressure": 3.5,
                "Motor_RPM": 1400.0,
                "Current": 10.0,
                "Working_Hours": 12.0,
                "Machine_ID": "MCH-01",
                "Maintenance_Note": "A-101: Rutin kontrol tamamlandı.",
                "Archived_Task": "A-101",
            },
        ),
        (
            "Örnek 2 - Aşırı Isınma ve Yüksek Akım Anomalisi",
            {
                "Temperature": 98.5,
                "Vibration": 1.85,
                "Pressure": 3.9,
                "Motor_RPM": 1820.0,
                "Current": 24.5,
                "Working_Hours": 21.0,
                "Machine_ID": "MCH-04",
                "Maintenance_Note": "A-103: Rulman kontrolü planlandı.",
                "Archived_Task": "A-103",
            },
        ),
    ]

    print("=" * 84)
    print("FAZ 9 - BAĞIMSIZ TAHMİN MODÜLÜ (predict.py) - YENİDEN EĞİTİMSİZ ÇIKARIM")
    print("=" * 84)
    print(f"Yüklenen model : {predictor.model_label} ({predictor.model_path.name})")
    print(f"Scaler dosyası : {predictor.scaler_path.name}")
    print(f"Anomali eşiği  : {predictor.threshold:.6f} (MSE, 95. yüzdelik)")
    print("-" * 84)

    batch_results = predictor.predict_batch([rec for _, rec in demo_records])
    for (title, _), res in zip(demo_records, batch_results):
        print(f"{title}")
        print(
            f"  Tahmin : {res['label']} (is_anomaly={res['is_anomaly']}) | "
            f"Hata (MSE) = {res['reconstruction_error']:.6f} | "
            f"Eşik = {res['threshold']:.6f}"
        )
        print(f"  Yoksayılan meta veriler: {res['ignored_metadata_fields']}")
    print("=" * 84)


def main() -> None:
    """Komut satırından tekil JSON, toplu CSV veya demo anomali tahmini çalıştırır."""
    parser = argparse.ArgumentParser(
        description="Kaydedilmiş Autoencoder modeliyle yeniden eğitimsiz anomali tahmini."
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help='Tekil sensör kaydı JSON dizesi, ör: \'{"Temperature": 50, ...}\'',
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Toplu tahmin yapılacak CSV dosyasının yolu.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Model yapılandırma dosyası yolu (varsayılan: config.json).",
    )
    args = parser.parse_args()

    predictor = AnomalyPredictor(config_path=args.config)

    if args.json:
        record = json.loads(args.json)
        result = predictor.predict_single(record)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    if args.csv:
        df = pd.read_csv(args.csv, encoding="utf-8")
        results = predictor.predict_batch(df)
        n_anom = sum(r["is_anomaly"] for r in results)
        print(
            f"Toplu tahmin tamamlandı: {len(results)} kayıt | "
            f"Normal = {len(results) - n_anom}, Anomali = {n_anom}"
        )
        print(json.dumps(results[:5], indent=2, ensure_ascii=False))
        return

    _run_demo(predictor)


if __name__ == "__main__":
    main()
