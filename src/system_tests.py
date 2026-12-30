"""Endüstriyel anomali tespit sistemi doğrulama testleri (Faz 8).

Bu modül, eğitilmiş ve kaydedilmiş anomali tespit sisteminin (`predict.py`,
`models/anomaly_model.keras`, `models/scaler.pkl`, `config.json`) aşağıdaki
8 zorunlu senaryoda kararlı, tutarlı ve kontrollü davrandığını doğrular:
  1. Normal çalışma değerleri
  2. Aşırı sıcaklık
  3. Yüksek titreşim
  4. Negatif motor devri (kontrollü doğrulama hatası)
  5. Eksik sensör bilgisi (kontrollü doğrulama hatası)
  6. Sayısal sensör alanına metin girilmesi (kontrollü doğrulama hatası)
  7. Sensör değerlerinin tamamının sıfır olması
  8. Sensör değerleri aynı, bakım (`Maintenance_Note`) ve arşiv (`Archived_Task`)
     kayıtları farklı iki makine (birebir aynı hata ve tahmin doğrulaması)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from predict import (
    DEFAULT_CONFIG_PATH,
    AnomalyPredictor,
    SensorInputValidationError,
)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_PATH: Path = PROJECT_ROOT / "outputs" / "system_test_report.json"


@dataclass
class ScenarioResult:
    """Tek bir sistem doğrulama senaryosunun sonucunu saklar."""

    scenario_id: int
    name: str
    passed: bool
    expected: str
    actual: str
    reconstruction_error: float | None = None
    threshold: float | None = None
    details: str = ""


def run_system_tests(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    report_path: Path | str | None = DEFAULT_REPORT_PATH,
    verbose: bool = True,
) -> List[ScenarioResult]:
    """8 sistem doğrulama senaryosunu çalıştırır, sonuçları raporlar ve doğrular."""
    predictor = AnomalyPredictor(config_path=config_path)
    threshold = predictor.threshold
    results: List[ScenarioResult] = []

    # ------------------------------------------------------------------
    # Senaryo 1: Normal çalışma değerleri
    # ------------------------------------------------------------------
    normal_input = {
        "Temperature": 50.0,
        "Vibration": 0.78,
        "Pressure": 3.55,
        "Motor_RPM": 1400.0,
        "Current": 10.0,
        "Working_Hours": 12.0,
    }
    res1 = predictor.predict_single(normal_input)
    passed1 = res1["is_anomaly"] == 0 and res1["reconstruction_error"] <= threshold
    results.append(
        ScenarioResult(
            scenario_id=1,
            name="Normal çalışma değerleri",
            passed=passed1,
            expected="Normal (is_anomaly=0, hata <= eşik)",
            actual=f"{res1['label']} (is_anomaly={res1['is_anomaly']})",
            reconstruction_error=res1["reconstruction_error"],
            threshold=threshold,
            details="Tüm sensörler normal çalışma sınırları içindedir.",
        )
    )

    # ------------------------------------------------------------------
    # Senaryo 2: Aşırı sıcaklık
    # ------------------------------------------------------------------
    overheat_input = {
        "Temperature": 110.0,
        "Vibration": 0.85,
        "Pressure": 3.50,
        "Motor_RPM": 1420.0,
        "Current": 10.5,
        "Working_Hours": 14.0,
    }
    res2 = predictor.predict_single(overheat_input)
    passed2 = res2["is_anomaly"] == 1 and res2["reconstruction_error"] > threshold
    results.append(
        ScenarioResult(
            scenario_id=2,
            name="Aşırı sıcaklık",
            passed=passed2,
            expected="Anomali (is_anomaly=1, hata > eşik)",
            actual=f"{res2['label']} (is_anomaly={res2['is_anomaly']})",
            reconstruction_error=res2["reconstruction_error"],
            threshold=threshold,
            details="Temperature=110.0 C normal üst sınırın (65 C) oldukça üzerindedir.",
        )
    )

    # ------------------------------------------------------------------
    # Senaryo 3: Yüksek titreşim
    # ------------------------------------------------------------------
    high_vib_input = {
        "Temperature": 52.0,
        "Vibration": 4.80,
        "Pressure": 3.45,
        "Motor_RPM": 1390.0,
        "Current": 10.2,
        "Working_Hours": 11.0,
    }
    res3 = predictor.predict_single(high_vib_input)
    passed3 = res3["is_anomaly"] == 1 and res3["reconstruction_error"] > threshold
    results.append(
        ScenarioResult(
            scenario_id=3,
            name="Yüksek titreşim",
            passed=passed3,
            expected="Anomali (is_anomaly=1, hata > eşik)",
            actual=f"{res3['label']} (is_anomaly={res3['is_anomaly']})",
            reconstruction_error=res3["reconstruction_error"],
            threshold=threshold,
            details="Vibration=4.80 normal üst sınırın (1.50) çok üzerindedir.",
        )
    )

    # ------------------------------------------------------------------
    # Senaryo 4: Negatif motor devri
    # ------------------------------------------------------------------
    neg_rpm_input = {
        "Temperature": 50.0,
        "Vibration": 0.75,
        "Pressure": 3.50,
        "Motor_RPM": -500.0,
        "Current": 10.0,
        "Working_Hours": 10.0,
    }
    try:
        predictor.predict_single(neg_rpm_input)
        results.append(
            ScenarioResult(
                scenario_id=4,
                name="Negatif motor devri",
                passed=False,
                expected="SensorInputValidationError (kontrollü reddetme)",
                actual="Hata fırlatılmadı (beklenmeyen davranış)",
                details="Negatif Motor_RPM değeri engellenemedi.",
            )
        )
    except SensorInputValidationError as exc:
        results.append(
            ScenarioResult(
                scenario_id=4,
                name="Negatif motor devri",
                passed=True,
                expected="SensorInputValidationError (kontrollü reddetme)",
                actual=f"Kontrollü hata üretildi: {exc}",
                details="Fiziksel olarak geçersiz negatif motor devri model çağrısından önce yakalandı.",
            )
        )

    # ------------------------------------------------------------------
    # Senaryo 5: Eksik sensör bilgisi
    # ------------------------------------------------------------------
    missing_sensor_input = {
        "Temperature": 50.0,
        "Vibration": 0.75,
        # Pressure kasıtlı olarak eksik bırakıldı
        "Motor_RPM": 1400.0,
        "Current": 10.0,
        "Working_Hours": 10.0,
    }
    try:
        predictor.predict_single(missing_sensor_input)
        results.append(
            ScenarioResult(
                scenario_id=5,
                name="Eksik sensör bilgisi",
                passed=False,
                expected="SensorInputValidationError (eksik alan bildirimi)",
                actual="Hata fırlatılmadı (beklenmeyen davranış)",
                details="Eksik 'Pressure' sensörü engellenemedi.",
            )
        )
    except SensorInputValidationError as exc:
        results.append(
            ScenarioResult(
                scenario_id=5,
                name="Eksik sensör bilgisi",
                passed="Pressure" in str(exc),
                expected="SensorInputValidationError (eksik alan bildirimi)",
                actual=f"Kontrollü hata üretildi: {exc}",
                details="Eksik sensör alanı açıkça raporlanarak kontrolsüz çökme önlendi.",
            )
        )

    # ------------------------------------------------------------------
    # Senaryo 6: Sayısal sensör alanına metin girilmesi
    # ------------------------------------------------------------------
    text_sensor_input: Dict[str, Any] = {
        "Temperature": "yuksek_sicaklik",
        "Vibration": 0.75,
        "Pressure": 3.50,
        "Motor_RPM": 1400.0,
        "Current": 10.0,
        "Working_Hours": 10.0,
    }
    try:
        predictor.predict_single(text_sensor_input)
        results.append(
            ScenarioResult(
                scenario_id=6,
                name="Sayısal sensör alanına metin girilmesi",
                passed=False,
                expected="SensorInputValidationError (metin girişi reddi)",
                actual="Hata fırlatılmadı (beklenmeyen davranış)",
                details="Metin girişi engellenemedi.",
            )
        )
    except SensorInputValidationError as exc:
        results.append(
            ScenarioResult(
                scenario_id=6,
                name="Sayısal sensör alanına metin girilmesi",
                passed="Temperature" in str(exc),
                expected="SensorInputValidationError (metin girişi reddi)",
                actual=f"Kontrollü hata üretildi: {exc}",
                details="Metin değeri sayısal doğrulama katmanında kontrollü şekilde reddedildi.",
            )
        )

    # ------------------------------------------------------------------
    # Senaryo 7: Sensör değerlerinin tamamının sıfır olması
    # ------------------------------------------------------------------
    all_zero_input = {
        "Temperature": 0.0,
        "Vibration": 0.0,
        "Pressure": 0.0,
        "Motor_RPM": 0.0,
        "Current": 0.0,
        "Working_Hours": 0.0,
    }
    res7 = predictor.predict_single(all_zero_input)
    passed7 = res7["is_anomaly"] == 1 and res7["reconstruction_error"] > threshold
    results.append(
        ScenarioResult(
            scenario_id=7,
            name="Sensör değerlerinin tamamının sıfır olması",
            passed=passed7,
            expected="Anomali (is_anomaly=1, hata > eşik)",
            actual=f"{res7['label']} (is_anomaly={res7['is_anomaly']})",
            reconstruction_error=res7["reconstruction_error"],
            threshold=threshold,
            details=(
                "Tüm sensörlerin 0 olması (sensör kopması / duruş / ölçüm kaybı uç durumu) "
                "normal dağılımdan büyük sapma gösterdiği için anomali olarak tespit edildi."
            ),
        )
    )

    # ------------------------------------------------------------------
    # Senaryo 8: Sensör değerleri aynı, Maintenance_Note ve Archived_Task farklı iki makine
    # ------------------------------------------------------------------
    machine_a = {
        "Record_ID": "REC-9001",
        "Machine_ID": "MCH-01",
        "Temperature": 51.4,
        "Vibration": 0.82,
        "Pressure": 3.60,
        "Motor_RPM": 1410.0,
        "Current": 10.3,
        "Working_Hours": 13.5,
        "Maintenance_Note": "A-101: Periyodik sıcaklık ve akım sensörü kalibrasyonu tamamlandı.",
        "Archived_Task": "A-101",
    }
    machine_b = {
        "Record_ID": "REC-9002",
        "Machine_ID": "MCH-12",
        "Temperature": 51.4,
        "Vibration": 0.82,
        "Pressure": 3.60,
        "Motor_RPM": 1410.0,
        "Current": 10.3,
        "Working_Hours": 13.5,
        "Maintenance_Note": "A-107: Pompa yük dengeleme ve basınç regülatörü bakımı yapıldı.",
        "Archived_Task": "A-107",
    }
    res8_a = predictor.predict_single(machine_a)
    res8_b = predictor.predict_single(machine_b)

    error_diff = abs(res8_a["reconstruction_error"] - res8_b["reconstruction_error"])
    same_error = error_diff == 0.0
    same_decision = res8_a["is_anomaly"] == res8_b["is_anomaly"]
    passed8 = same_error and same_decision

    results.append(
        ScenarioResult(
            scenario_id=8,
            name="Aynı sensör, farklı Maintenance_Note ve Archived_Task (2 makine)",
            passed=passed8,
            expected="Birebir eşit yeniden oluşturma hatası (fark=0.0) ve aynı anomali kararı",
            actual=(
                f"MCH-01: {res8_a['label']} (MSE={res8_a['reconstruction_error']:.6f}) | "
                f"MCH-12: {res8_b['label']} (MSE={res8_b['reconstruction_error']:.6f}) | "
                f"Fark={error_diff:.3e}"
            ),
            reconstruction_error=res8_a["reconstruction_error"],
            threshold=threshold,
            details=(
                "Teknik gerekçe: Record_ID, Machine_ID, Maintenance_Note ve Archived_Task "
                "idari/metinsel meta veriler olup fiziksel sensör ölçümü taşımaz. Ön işleme "
                "ve çıkarım (predict.py) aşamalarında yalnızca 6 sayısal sensör özelliği "
                "modele iletildiği için aynı fiziksel sensör değerlerine sahip iki makine "
                "birebir aynı ölçekli girdi vektörüne, aynı yeniden oluşturma hatasına ve "
                "aynı anomali kararına sahiptir."
            ),
        )
    )

    if report_path is not None:
        r_path = Path(report_path)
        r_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_label": predictor.model_label,
            "threshold": threshold,
            "total_scenarios": len(results),
            "passed_scenarios": sum(1 for r in results if r.passed),
            "all_passed": all(r.passed for r in results),
            "scenarios": [asdict(r) for r in results],
        }
        with open(r_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    if verbose:
        print_system_test_summary(results, predictor.model_label, threshold, report_path)

    if not all(r.passed for r in results):
        failed = [f"#{r.scenario_id} ({r.name})" for r in results if not r.passed]
        raise AssertionError(f"Başarısız sistem doğrulama senaryoları: {', '.join(failed)}")

    return results


def print_system_test_summary(
    results: List[ScenarioResult],
    model_label: str,
    threshold: float,
    report_path: Path | str | None,
) -> None:
    """8 sistem doğrulama senaryosunun özetini okunaklı biçimde konsola yazdırır."""
    passed_count = sum(1 for r in results if r.passed)
    print("=" * 92)
    print("FAZ 8 - SİSTEM DOĞRULAMA TESTLERİ RAPORU (8 SENARYO)")
    print("=" * 92)
    print(f"Test edilen model : {model_label}")
    print(f"Anomali eşiği     : {threshold:.6f} (MSE, 95. yüzdelik)")
    print(f"Genel sonuç       : {passed_count}/{len(results)} senaryo BAŞARILI")
    print("-" * 92)
    for r in results:
        status = "GEÇTİ" if r.passed else "KALDI"
        print(f"[Senaryo {r.scenario_id}] [{status}] {r.name}")
        print(f"  Beklenen : {r.expected}")
        print(f"  Gerçek   : {r.actual}")
        if r.reconstruction_error is not None:
            print(
                f"  Hata/Eşik: MSE = {r.reconstruction_error:.6f} | "
                f"Eşik = {r.threshold:.6f}"
            )
        print(f"  Açıklama : {r.details}")
        print("-" * 92)
    if report_path is not None:
        print(f"Test raporu kaydedildi: {report_path}")
    print("=" * 92)


def main() -> None:
    """Komut satırından 8 sistem doğrulama senaryosunu çalıştırır."""
    run_system_tests(verbose=True)


if __name__ == "__main__":
    main()
