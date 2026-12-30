"""Kayıp fonksiyonu deneyleri ve model eğitim modülü (Faz 5).

Bu modül, aynı Autoencoder mimarisine ve birebir aynı başlangıç ağırlıklarına
sahip üç bağımsız modeli (Model A: MSE, Model B: MAE, Model C: Huber delta=1.0)
tamamen aynı veri ve hiperparametrelerle (Adam lr=0.001, 20 epoch, batch_size=32)
eğitir; başlangıç ağırlık eşitliğini programatik olarak doğrular, eğitim
sürelerini, epoch bazlı kayıpları, iterasyon sayılarını ve kayıp grafiklerini
`outputs/` klasörüne kaydeder.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras

from src.model_builder import (
    DEFAULT_RANDOM_STATE,
    INPUT_DIM,
    create_identically_initialized_models,
    set_global_seed,
    validate_architecture,
    verify_identical_weights,
)
from src.preprocessing import (
    DEFAULT_DATASET_PATH,
    PreprocessedData,
    preprocess_dataset,
)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
DEFAULT_EXPERIMENT_MODELS_DIR: Path = DEFAULT_OUTPUTS_DIR / "experiment_models"

# Faz 5 ortak eğitim hiperparametreleri
LEARNING_RATE: float = 0.001
EPOCHS: int = 20
BATCH_SIZE: int = 32
HUBER_DELTA: float = 1.0

EXPERIMENT_CONFIGS: Tuple[Dict[str, object], ...] = (
    {
        "key": "mse",
        "model_label": "Model A (MSE)",
        "model_name": "autoencoder_mse",
        "loss_name": "MeanSquaredError",
        "huber_delta": None,
        "color": "#1f77b4",
    },
    {
        "key": "mae",
        "model_label": "Model B (MAE)",
        "model_name": "autoencoder_mae",
        "loss_name": "MeanAbsoluteError",
        "huber_delta": None,
        "color": "#2ca02c",
    },
    {
        "key": "huber",
        "model_label": "Model C (Huber)",
        "model_name": "autoencoder_huber",
        "loss_name": "Huber",
        "huber_delta": HUBER_DELTA,
        "color": "#d62728",
    },
)


@dataclass
class ModelTrainingResult:
    """Tek bir deney modelinin eğitim metriklerini ve kayıp tarihçesini saklar."""

    key: str
    model_label: str
    model_name: str
    loss_name: str
    huber_delta: float | None
    optimizer: str
    learning_rate: float
    epochs: int
    batch_size: int
    train_samples: int
    val_samples: int
    steps_per_epoch: int
    total_iterations: int
    training_time_sec: float
    train_loss_history: List[float]
    val_loss_history: List[float]
    final_train_loss: float
    final_val_loss: float
    model_path: str


def _build_loss_object(loss_key: str, huber_delta: float | None) -> keras.losses.Loss:
    """Deney anahtarına karşılık gelen Keras kayıp fonksiyonu nesnesini oluşturur."""
    if loss_key == "mse":
        return keras.losses.MeanSquaredError()
    if loss_key == "mae":
        return keras.losses.MeanAbsoluteError()
    if loss_key == "huber":
        delta = HUBER_DELTA if huber_delta is None else float(huber_delta)
        return keras.losses.Huber(delta=delta)
    raise ValueError(f"Desteklenmeyen kayıp fonksiyonu anahtarı: {loss_key}")


def plot_individual_loss_curve(
    result: ModelTrainingResult,
    output_path: Path,
    color: str,
) -> Path:
    """Tek bir model için eğitim ve doğrulama kayıp eğrisini çizer ve kaydeder."""
    epochs_axis = np.arange(1, result.epochs + 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    ax.plot(
        epochs_axis,
        result.train_loss_history,
        marker="o",
        linewidth=2.0,
        markersize=4.5,
        color=color,
        label="Eğitim Kaybı (Train Loss)",
    )
    ax.plot(
        epochs_axis,
        result.val_loss_history,
        marker="s",
        linewidth=2.0,
        markersize=4.5,
        linestyle="--",
        color="#333333",
        label="Doğrulama Kaybı (Val Loss)",
    )

    loss_title = (
        f"{result.loss_name} (delta={result.huber_delta})"
        if result.huber_delta is not None
        else result.loss_name
    )
    ax.set_title(f"{result.model_label} - Eğitim ve Doğrulama Kaybı\n({loss_title})", fontsize=11)
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel(f"Kayıp Değeri ({result.key.upper()})", fontsize=10)
    ax.set_xticks(epochs_axis)
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_comparative_loss_curves(
    results: Dict[str, ModelTrainingResult],
    output_path: Path,
) -> Path:
    """Üç modelin eğitim ve doğrulama kayıp eğrilerini karşılaştırmalı olarak kaydeder."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=150, sharex=True)

    for ax, cfg in zip(axes, EXPERIMENT_CONFIGS):
        key = str(cfg["key"])
        color = str(cfg["color"])
        res = results[key]
        epochs_axis = np.arange(1, res.epochs + 1)

        ax.plot(
            epochs_axis,
            res.train_loss_history,
            marker="o",
            linewidth=2.0,
            markersize=4.0,
            color=color,
            label="Train Loss",
        )
        ax.plot(
            epochs_axis,
            res.val_loss_history,
            marker="s",
            linewidth=2.0,
            markersize=4.0,
            linestyle="--",
            color="#222222",
            label="Val Loss",
        )
        subtitle = (
            f"{res.model_label} (delta={res.huber_delta})"
            if res.huber_delta is not None
            else res.model_label
        )
        ax.set_title(subtitle, fontsize=11)
        ax.set_xlabel("Epoch", fontsize=9.5)
        ax.set_ylabel(f"Kayıp ({key.upper()})", fontsize=9.5)
        ax.set_xticks(np.arange(1, res.epochs + 1, 2))
        ax.grid(True, linestyle=":", alpha=0.65)
        ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle(
        "Kayıp Fonksiyonu Deneyleri - Eğitim ve Doğrulama Kayıp Eğrileri Karşılaştırması "
        "(Adam lr=0.001, 20 Epoch, Batch=32)",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_training_experiments(
    data: PreprocessedData | None = None,
    csv_path: Path | str = DEFAULT_DATASET_PATH,
    outputs_dir: Path | str = DEFAULT_OUTPUTS_DIR,
    experiment_models_dir: Path | str = DEFAULT_EXPERIMENT_MODELS_DIR,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    random_state: int = DEFAULT_RANDOM_STATE,
    verbose: bool = True,
) -> Tuple[Dict[str, keras.Model], Dict[str, ModelTrainingResult], PreprocessedData]:
    """Üç bağımsız Autoencoder modelini eşit başlangıç ağırlıklarıyla eğitir."""
    if data is None:
        data = preprocess_dataset(
            csv_path=csv_path,
            random_state=random_state,
            verbose=False,
        )

    out_dir = Path(outputs_dir)
    models_dir = Path(experiment_models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Eşit başlangıç ağırlıklarına sahip 3 bağımsız model oluştur
    model_names = [str(cfg["model_name"]) for cfg in EXPERIMENT_CONFIGS]
    created_models, _ = create_identically_initialized_models(
        model_names=model_names,
        input_dim=INPUT_DIM,
        seed=random_state,
    )

    # Mimarinin birebir uygunluğunu doğrula
    for model in created_models.values():
        validate_architecture(model)

    # 2. Eğitim öncesinde başlangıç ağırlıklarının birebir eşitliğini doğrula
    initial_weights_equal = verify_identical_weights(
        list(created_models.values()),
        atol=0.0,
    )
    if not initial_weights_equal:
        raise RuntimeError(
            "Eğitim öncesi doğrulama başarısız: modellerin başlangıç ağırlıkları eşit değil!"
        )

    train_samples = int(data.X_train.shape[0])
    val_samples = int(data.X_val.shape[0])
    steps_per_epoch = int(math.ceil(train_samples / batch_size))
    iterations_per_model = steps_per_epoch * epochs

    trained_models: Dict[str, keras.Model] = {}
    training_results: Dict[str, ModelTrainingResult] = {}

    # 3. Her modeli bağımsız olarak aynı veri, aynı hiperparametreler ve aynı
    #    mini-batch karıştırma sırasıyla eğit
    for cfg in EXPERIMENT_CONFIGS:
        key = str(cfg["key"])
        model_label = str(cfg["model_label"])
        model_name = str(cfg["model_name"])
        loss_name = str(cfg["loss_name"])
        huber_delta = cfg["huber_delta"]
        color = str(cfg["color"])

        model = created_models[model_name]
        loss_obj = _build_loss_object(key, huber_delta)
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

        model.compile(optimizer=optimizer, loss=loss_obj)

        # Mini-batch sırasının 3 model için de aynı olması adına eğitim öncesi tohumu sabitle
        set_global_seed(random_state)
        start_time = time.perf_counter()
        history = model.fit(
            x=data.X_train,
            y=data.X_train,
            validation_data=(data.X_val, data.X_val),
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            verbose=0,
        )
        elapsed_sec = float(time.perf_counter() - start_time)

        train_loss_hist = [float(v) for v in history.history["loss"]]
        val_loss_hist = [float(v) for v in history.history["val_loss"]]

        model_file = models_dir / f"model_{key}.keras"
        model.save(model_file)

        res = ModelTrainingResult(
            key=key,
            model_label=model_label,
            model_name=model_name,
            loss_name=loss_name,
            huber_delta=float(huber_delta) if huber_delta is not None else None,
            optimizer="Adam",
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
            train_samples=train_samples,
            val_samples=val_samples,
            steps_per_epoch=steps_per_epoch,
            total_iterations=iterations_per_model,
            training_time_sec=elapsed_sec,
            train_loss_history=train_loss_hist,
            val_loss_history=val_loss_hist,
            final_train_loss=train_loss_hist[-1],
            final_val_loss=val_loss_hist[-1],
            model_path=str(model_file.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        )

        trained_models[key] = model
        training_results[key] = res

        plot_individual_loss_curve(
            result=res,
            output_path=out_dir / f"loss_curve_{key}.png",
            color=color,
        )

    # Karşılaştırmalı kayıp grafiği
    plot_comparative_loss_curves(
        results=training_results,
        output_path=out_dir / "loss_curves_comparison.png",
    )

    # Eğitim metadata ve tarihçe özetini JSON olarak kaydet
    combined_iterations = sum(r.total_iterations for r in training_results.values())
    summary_payload = {
        "random_state": random_state,
        "initial_weights_verified_identical": initial_weights_equal,
        "hyperparameters": {
            "optimizer": "Adam",
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
            "huber_delta": HUBER_DELTA,
        },
        "data_shapes": {
            "X_train": list(data.X_train.shape),
            "X_val": list(data.X_val.shape),
            "X_test": list(data.X_test.shape),
        },
        "steps_per_epoch": steps_per_epoch,
        "iterations_per_model": iterations_per_model,
        "total_iterations_all_three_models": combined_iterations,
        "models": {k: asdict(v) for k, v in training_results.items()},
    }

    history_path = out_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    if verbose:
        print_training_summary(summary_payload)

    return trained_models, training_results, data


def print_training_summary(payload: dict) -> None:
    """Faz 5 eğitim sonuçlarını ve iterasyon hesaplarını konsola yazdırır."""
    print("=" * 84)
    print("FAZ 5 - KAYIP FONKSİYONU DENEYLERİ VE EĞİTİM ÖZET RAPORU")
    print("=" * 84)
    print(
        f"Başlangıç ağırlıkları birebir eşit mi : "
        f"{payload['initial_weights_verified_identical']}"
    )
    hp = payload["hyperparameters"]
    print(
        f"Ortak hiperparametreler               : "
        f"Optimizer={hp['optimizer']}, lr={hp['learning_rate']}, "
        f"epochs={hp['epochs']}, batch_size={hp['batch_size']}, "
        f"huber_delta={hp['huber_delta']}"
    )
    print(
        f"İterasyon hesabı                      : "
        f"ceil({payload['data_shapes']['X_train'][0]} / {hp['batch_size']}) = "
        f"{payload['steps_per_epoch']} iterasyon/epoch | "
        f"Model başına = {payload['iterations_per_model']} | "
        f"3 model toplam = {payload['total_iterations_all_three_models']}"
    )
    print("-" * 84)
    print(
        f"{'Model':<18} {'Kayıp':<18} {'Süre (sn)':>10} "
        f"{'Son Train Loss':>16} {'Son Val Loss':>16}"
    )
    print("-" * 84)
    for key in ("mse", "mae", "huber"):
        m = payload["models"][key]
        loss_desc = (
            f"{m['loss_name']}({m['huber_delta']})"
            if m["huber_delta"] is not None
            else m["loss_name"]
        )
        print(
            f"{m['model_label']:<18} {loss_desc:<18} {m['training_time_sec']:>10.3f} "
            f"{m['final_train_loss']:>16.6f} {m['final_val_loss']:>16.6f}"
        )
    print("=" * 84)


def main() -> None:
    """Komut satırından Faz 5 kayıp fonksiyonu deneylerini çalıştırır."""
    run_training_experiments(verbose=True)


if __name__ == "__main__":
    main()
