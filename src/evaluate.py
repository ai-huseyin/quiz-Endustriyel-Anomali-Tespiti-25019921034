"""Anomali tespiti, eşik değeri belirleme, performans analizi ve en iyi model kaydı (Faz 6, 7 ve 9).

Bu modül:
1. (Faz 6) Üç eğitilmiş Autoencoder modeli için yalnızca doğrulama kümesi (`X_val`)
   üzerinde ortak yeniden oluşturma hatası metriğini (örnek bazlı MSE) hesaplar ve
   her modelin anomali eşik değerini kendi doğrulama hatalarının 95. yüzdeliği olarak
   belirler. Test kümesi (`X_test`) eşik belirleme veya eğitim sürecinde kesinlikle
   kullanılmaz.
2. (Faz 7) Test kümesinde Accuracy, Precision, Recall, F1-Score, doğrulama/test
   yeniden oluşturma MSE ve MAE, eğitim süresi ve eşik değerini hesaplar; her model
   için ayrı Confusion Matrix görselini `outputs/` klasörüne ve karşılaştırma
   tablosunu `outputs/results.csv` dosyasına kaydeder.
3. (Faz 9) Doğrulama kümesindeki ortak yeniden oluşturma MSE değerine göre en
   başarılı modeli seçer; `models/anomaly_model.keras`, `models/scaler.pkl` ve
   `config.json` dosyalarını kaydedip yeniden yükleme tutarlılığını (`< 1e-6`) doğrular.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow import keras

from src.preprocessing import (
    DEFAULT_DATASET_PATH,
    DEFAULT_RANDOM_STATE,
    EXCLUDED_COLUMNS_REASONS,
    SENSOR_COLUMNS,
    PreprocessedData,
    preprocess_dataset,
)
from src.train import (
    DEFAULT_EXPERIMENT_MODELS_DIR,
    DEFAULT_OUTPUTS_DIR,
    EXPERIMENT_CONFIGS,
    run_training_experiments,
)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR: Path = PROJECT_ROOT / "models"
DEFAULT_BEST_MODEL_PATH: Path = DEFAULT_MODELS_DIR / "anomaly_model.keras"
DEFAULT_SCALER_PATH: Path = DEFAULT_MODELS_DIR / "scaler.pkl"
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config.json"

THRESHOLD_PERCENTILE: float = 95.0
RELOAD_ATOL: float = 1e-6


def compute_sample_mse(x_true: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    """Örnek bazlı yeniden oluşturma MSE vektörünü hesaplar: mean((x - x_hat)^2)."""
    x_true_arr = np.asarray(x_true, dtype=np.float64)
    x_pred_arr = np.asarray(x_pred, dtype=np.float64)
    return np.mean(np.square(x_true_arr - x_pred_arr), axis=1)


def compute_sample_mae(x_true: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    """Örnek bazlı yeniden oluşturma MAE vektörünü hesaplar: mean(|x - x_hat|)."""
    x_true_arr = np.asarray(x_true, dtype=np.float64)
    x_pred_arr = np.asarray(x_pred, dtype=np.float64)
    return np.mean(np.abs(x_true_arr - x_pred_arr), axis=1)


def determine_threshold_from_validation(
    model: keras.Model,
    X_val: np.ndarray,
    percentile: float = THRESHOLD_PERCENTILE,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Anomali eşik değerini YALNIZCA X_val yeniden oluşturma MSE hatalarından hesaplar."""
    val_reconstructed = model.predict(X_val, verbose=0)
    val_mse_errors = compute_sample_mse(X_val, val_reconstructed)
    val_mae_errors = compute_sample_mae(X_val, val_reconstructed)
    threshold = float(np.percentile(val_mse_errors, percentile))
    return threshold, val_mse_errors, val_mae_errors


def predict_anomalies_with_threshold(
    model: keras.Model,
    X_eval: np.ndarray,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Verilen eşik değeriyle ortak MSE hatası üzerinden 0/1 anomali tahminleri üretir."""
    reconstructed = model.predict(X_eval, verbose=0)
    mse_errors = compute_sample_mse(X_eval, reconstructed)
    mae_errors = compute_sample_mae(X_eval, reconstructed)
    y_pred = (mse_errors > threshold).astype(np.int32)
    return y_pred, mse_errors, mae_errors


def plot_confusion_matrix(
    cm: np.ndarray,
    model_label: str,
    loss_desc: str,
    threshold: float,
    output_path: Path,
) -> Path:
    """Tek bir model için okunaklı Confusion Matrix görseli oluşturur ve kaydeder."""
    fig, ax = plt.subplots(figsize=(5.8, 4.8), dpi=150)

    total = int(cm.sum())
    annot = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            pct = (100.0 * cm[r, c] / total) if total > 0 else 0.0
            annot[r, c] = f"{cm[r, c]}\n({pct:.1f}%)"

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=0.8,
        linecolor="#dddddd",
        xticklabels=["Normal (0)", "Anomali (1)"],
        yticklabels=["Normal (0)", "Anomali (1)"],
        ax=ax,
    )
    ax.set_title(
        f"Confusion Matrix - {model_label}\n({loss_desc} | Eşik={threshold:.6f})",
        fontsize=10.5,
        pad=10,
    )
    ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=10)
    ax.set_ylabel("Gerçek Sınıf", fontsize=10)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _load_trained_artifacts(
    outputs_dir: Path,
    experiment_models_dir: Path,
    csv_path: Path | str,
    random_state: int,
) -> Tuple[Dict[str, keras.Model], dict, PreprocessedData]:
    """Eğitilmiş deney modellerini ve eğitim geçmişini diskten yükler (yoksa eğitir)."""
    history_path = outputs_dir / "training_history.json"
    expected_model_files = {
        str(cfg["key"]): experiment_models_dir / f"model_{cfg['key']}.keras"
        for cfg in EXPERIMENT_CONFIGS
    }

    if history_path.exists() and all(p.exists() for p in expected_model_files.values()):
        with open(history_path, "r", encoding="utf-8") as f:
            training_payload = json.load(f)
        models = {
            key: keras.models.load_model(path)
            for key, path in expected_model_files.items()
        }
        data = preprocess_dataset(
            csv_path=csv_path,
            random_state=random_state,
            verbose=False,
        )
        return models, training_payload, data

    models, _, data = run_training_experiments(
        csv_path=csv_path,
        outputs_dir=outputs_dir,
        experiment_models_dir=experiment_models_dir,
        random_state=random_state,
        verbose=False,
    )
    with open(history_path, "r", encoding="utf-8") as f:
        training_payload = json.load(f)
    return models, training_payload, data


def save_best_model_and_verify_reload(
    best_key: str,
    best_model: keras.Model,
    best_row: dict,
    training_payload: dict,
    data: PreprocessedData,
    best_model_path: Path = DEFAULT_BEST_MODEL_PATH,
    scaler_path: Path = DEFAULT_SCALER_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict:
    """En iyi modeli, scaler'ı ve config.json'ı kaydeder; yeniden yükleme eşitliğini doğrular."""
    best_model_path.parent.mkdir(parents=True, exist_ok=True)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)

    # Kayıt öncesi tahmin referansı (X_test ham verisi üzerinden)
    X_test_scaled_before = data.scaler.transform(data.X_test_raw).astype(np.float32)
    threshold = float(best_row["threshold_p95"])
    pred_before, mse_before, _ = predict_anomalies_with_threshold(
        best_model,
        X_test_scaled_before,
        threshold=threshold,
    )

    # Kalıcı kayıt: model, scaler ve config.json
    best_model.save(best_model_path)
    joblib.dump(data.scaler, scaler_path)

    model_train_meta = training_payload["models"][best_key]
    config_payload = {
        "selected_model_key": best_key,
        "selected_model_label": best_row["model"],
        "selected_model_name": model_train_meta["model_name"],
        "loss_name": model_train_meta["loss_name"],
        "huber_delta": model_train_meta["huber_delta"],
        "selection_criterion": "lowest_validation_reconstruction_mse",
        "reconstruction_error_metric": "MSE",
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "threshold": threshold,
        "validation_reconstruction_mse": float(best_row["val_recon_mse"]),
        "validation_reconstruction_mae": float(best_row["val_recon_mae"]),
        "test_metrics": {
            "accuracy": float(best_row["accuracy"]),
            "precision": float(best_row["precision"]),
            "recall": float(best_row["recall"]),
            "f1_score": float(best_row["f1_score"]),
            "test_recon_mse": float(best_row["test_recon_mse"]),
            "test_recon_mae": float(best_row["test_recon_mae"]),
            "test_normal_recon_mse": float(best_row["test_normal_recon_mse"]),
            "test_anomaly_recon_mse": float(best_row["test_anomaly_recon_mse"]),
        },
        "feature_columns": list(SENSOR_COLUMNS),
        "excluded_columns": list(EXCLUDED_COLUMNS_REASONS.keys()),
        "model_path": str(best_model_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "scaler_path": str(scaler_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "hyperparameters": dict(training_payload["hyperparameters"]),
        "random_state": int(training_payload["random_state"]),
        "total_parameters": int(best_model.count_params()),
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, ensure_ascii=False)

    # Yeniden yükleme sonrası tutarlılık doğrulaması
    reloaded_model = keras.models.load_model(best_model_path)
    reloaded_scaler = joblib.load(scaler_path)
    with open(config_path, "r", encoding="utf-8") as f:
        reloaded_config = json.load(f)

    X_test_scaled_after = reloaded_scaler.transform(data.X_test_raw).astype(np.float32)
    pred_after, mse_after, _ = predict_anomalies_with_threshold(
        reloaded_model,
        X_test_scaled_after,
        threshold=float(reloaded_config["threshold"]),
    )

    max_abs_error_diff = float(np.max(np.abs(mse_before - mse_after)))
    predictions_identical = bool(np.array_equal(pred_before, pred_after))

    if max_abs_error_diff >= RELOAD_ATOL or not predictions_identical:
        raise RuntimeError(
            "Kayıt öncesi ve yeniden yükleme sonrası tahmin tutarsızlığı tespit edildi! "
            f"max_diff={max_abs_error_diff:.3e}, predictions_identical={predictions_identical}"
        )

    return {
        "best_model_path": str(best_model_path),
        "scaler_path": str(scaler_path),
        "config_path": str(config_path),
        "max_abs_mse_diff": max_abs_error_diff,
        "predictions_identical": predictions_identical,
        "tolerance": RELOAD_ATOL,
        "config": config_payload,
    }


def evaluate_all_models(
    models: Dict[str, keras.Model] | None = None,
    training_payload: dict | None = None,
    data: PreprocessedData | None = None,
    csv_path: Path | str = DEFAULT_DATASET_PATH,
    outputs_dir: Path | str = DEFAULT_OUTPUTS_DIR,
    experiment_models_dir: Path | str = DEFAULT_EXPERIMENT_MODELS_DIR,
    random_state: int = DEFAULT_RANDOM_STATE,
    save_best: bool = True,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, dict, dict | None]:
    """Faz 6, Faz 7 ve (isteğe bağlı) Faz 9 değerlendirme ve kayıt adımlarını yürütür."""
    out_dir = Path(outputs_dir)
    exp_dir = Path(experiment_models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if models is None or training_payload is None or data is None:
        models, training_payload, data = _load_trained_artifacts(
            outputs_dir=out_dir,
            experiment_models_dir=exp_dir,
            csv_path=csv_path,
            random_state=random_state,
        )

    # Doğrulama kümesinde hiç anomali bulunmadığını tekrar garanti et
    if int(np.sum(data.y_val == 1)) != 0:
        raise ValueError("Eşik belirleme için kullanılan doğrulama kümesinde anomali bulunamaz!")

    rows = []
    detailed_eval: Dict[str, dict] = {}

    for cfg in EXPERIMENT_CONFIGS:
        key = str(cfg["key"])
        model = models[key]
        train_meta = training_payload["models"][key]

        # FAZ 6: Eşik değeri YALNIZCA X_val üzerindeki ortak MSE hatalarından hesaplanır
        threshold, val_mse_errors, val_mae_errors = determine_threshold_from_validation(
            model=model,
            X_val=data.X_val,
            percentile=THRESHOLD_PERCENTILE,
        )

        # FAZ 6: Test kümesinde ortak MSE ile anomali tahmini
        y_pred, test_mse_errors, test_mae_errors = predict_anomalies_with_threshold(
            model=model,
            X_eval=data.X_test,
            threshold=threshold,
        )

        if y_pred.shape != data.y_test.shape:
            raise ValueError(
                f"Test tahmin boyutu uyuşmuyor: y_pred={y_pred.shape}, y_test={data.y_test.shape}"
            )

        # FAZ 7: Sınıflandırma ve yeniden oluşturma metrikleri
        acc = float(accuracy_score(data.y_test, y_pred))
        prec = float(precision_score(data.y_test, y_pred, zero_division=0))
        rec = float(recall_score(data.y_test, y_pred, zero_division=0))
        f1 = float(f1_score(data.y_test, y_pred, zero_division=0))

        cm = confusion_matrix(data.y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

        val_recon_mse = float(np.mean(val_mse_errors))
        val_recon_mae = float(np.mean(val_mae_errors))
        test_recon_mse = float(np.mean(test_mse_errors))
        test_recon_mae = float(np.mean(test_mae_errors))

        normal_mask = data.y_test == 0
        anomaly_mask = data.y_test == 1
        test_normal_mse = float(np.mean(test_mse_errors[normal_mask]))
        test_anomaly_mse = float(np.mean(test_mse_errors[anomaly_mask]))
        test_normal_mae = float(np.mean(test_mae_errors[normal_mask]))
        test_anomaly_mae = float(np.mean(test_mae_errors[anomaly_mask]))

        loss_desc = (
            f"{train_meta['loss_name']} (delta={train_meta['huber_delta']})"
            if train_meta["huber_delta"] is not None
            else str(train_meta["loss_name"])
        )

        cm_path = plot_confusion_matrix(
            cm=cm,
            model_label=str(train_meta["model_label"]),
            loss_desc=loss_desc,
            threshold=threshold,
            output_path=out_dir / f"confusion_matrix_{key}.png",
        )

        row = {
            "model_key": key,
            "model": train_meta["model_label"],
            "loss_function": loss_desc,
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1_score": round(f1, 6),
            "val_recon_mse": round(val_recon_mse, 6),
            "test_recon_mse": round(test_recon_mse, 6),
            "test_normal_recon_mse": round(test_normal_mse, 6),
            "test_anomaly_recon_mse": round(test_anomaly_mse, 6),
            "val_recon_mae": round(val_recon_mae, 6),
            "test_recon_mae": round(test_recon_mae, 6),
            "test_normal_recon_mae": round(test_normal_mae, 6),
            "test_anomaly_recon_mae": round(test_anomaly_mae, 6),
            "threshold_p95": round(threshold, 6),
            "training_time_sec": round(float(train_meta["training_time_sec"]), 4),
            "iterations": int(train_meta["total_iterations"]),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }
        rows.append(row)

        detailed_eval[key] = {
            "row": row,
            "confusion_matrix_path": str(cm_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "threshold_exact": threshold,
            "val_recon_mse_exact": val_recon_mse,
            "val_recon_mae_exact": val_recon_mae,
        }

    results_df = pd.DataFrame(rows)
    results_csv_path = out_dir / "results.csv"
    results_df.to_csv(results_csv_path, index=False, encoding="utf-8")

    # FAZ 9: Doğrulama kümesindeki ortak yeniden oluşturma MSE değerine göre en iyi modeli seç
    best_key = min(
        detailed_eval.keys(),
        key=lambda k: detailed_eval[k]["val_recon_mse_exact"],
    )
    best_row_exact = dict(detailed_eval[best_key]["row"])
    best_row_exact["threshold_p95"] = detailed_eval[best_key]["threshold_exact"]
    best_row_exact["val_recon_mse"] = detailed_eval[best_key]["val_recon_mse_exact"]
    best_row_exact["val_recon_mae"] = detailed_eval[best_key]["val_recon_mae_exact"]

    persistence_report = None
    if save_best:
        persistence_report = save_best_model_and_verify_reload(
            best_key=best_key,
            best_model=models[best_key],
            best_row=best_row_exact,
            training_payload=training_payload,
            data=data,
        )

    if verbose:
        print_evaluation_summary(results_df, best_key, persistence_report, results_csv_path)

    return results_df, detailed_eval, persistence_report


def print_evaluation_summary(
    results_df: pd.DataFrame,
    best_key: str,
    persistence_report: dict | None,
    results_csv_path: Path,
) -> None:
    """Faz 6, 7 ve 9 değerlendirme ve model kayıt sonuçlarını konsola yazdırır."""
    print("=" * 98)
    print("FAZ 6 & 7 - ANOMALİ TESPİTİ, EŞİK DEĞERİ VE MODEL PERFORMANS KARŞILAŞTIRMASI")
    print("=" * 98)
    display_cols = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "val_recon_mse",
        "test_recon_mse",
        "val_recon_mae",
        "test_recon_mae",
        "threshold_p95",
        "training_time_sec",
    ]
    print(results_df[display_cols].to_string(index=False))
    print("-" * 98)
    cm_cols = ["model", "tn", "fp", "fn", "tp", "test_normal_recon_mse", "test_anomaly_recon_mse"]
    print("Confusion Matrix ve Test Alt-Küme MSE Dağılımı:")
    print(results_df[cm_cols].to_string(index=False))
    print("-" * 98)
    print(f"Karşılaştırma tablosu kaydedildi : {results_csv_path}")
    print(f"Doğrulama MSE'ye göre en iyi model: {best_key.upper()}")
    if persistence_report is not None:
        print("-" * 98)
        print("FAZ 9 - EN İYİ MODEL KAYIT VE YENİDEN YÜKLEME DOĞRULAMASI")
        print(f"  Model dosyası                 : {persistence_report['best_model_path']}")
        print(f"  Scaler dosyası                : {persistence_report['scaler_path']}")
        print(f"  Config dosyası                : {persistence_report['config_path']}")
        print(
            f"  Kayıt öncesi/sonrası max fark : {persistence_report['max_abs_mse_diff']:.3e} "
            f"(tolerans < {persistence_report['tolerance']:.0e})"
        )
        print(
            f"  Tahminler birebir aynı mı     : {persistence_report['predictions_identical']}"
        )
    print("=" * 98)


def main() -> None:
    """Komut satırından Faz 6, Faz 7 ve Faz 9 adımlarını çalıştırır."""
    evaluate_all_models(save_best=True, verbose=True)


if __name__ == "__main__":
    main()
