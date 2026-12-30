"""Endüstriyel anomali tespiti için Autoencoder mimari modülü (Faz 4).

Bu modül, 6 sayısal sensör girdisini 3 boyutlu darboğaz (bottleneck) uzayına
sıkıştırıp yeniden oluşturan tam bağlantılı simetrik Autoencoder mimarisini
oluşturur, katman bazlı parametre sayılarını matematiksel olarak hesaplayıp
Keras `model.summary()` / `model.count_params()` çıktısıyla birebir doğrular
ve farklı kayıp fonksiyonlarıyla eğitilecek modellerin tamamen eşit başlangıç
ağırlıklarına sahip olmasını sağlayan ağırlık kopyalama mekanizmasını sunar.

Not (Kapsam Dışı A-105 Kaydı):
Arşivde yer alan A-105 kaydı (çıkışta 2 nöron, Softmax aktivasyonu, Categorical
Crossentropy kayıp fonksiyonu ve 100 epoch) denetimli sınıflandırma problemi için
yazılmış olup yalnızca normal verilerle eğitilen gözetimsiz yeniden oluşturma
tabanlı Autoencoder projemize uygun değildir; bu nedenle kasıtlı olarak uygulanmaz.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DEFAULT_RANDOM_STATE: int = 42
INPUT_DIM: int = 6

# Mimari spesifikasyonu: (katman_adi, noron_sayisi, aktivasyon)
AUTOENCODER_LAYER_SPEC: Tuple[Tuple[str, int, str], ...] = (
    ("encoder_dense_1", 64, "relu"),
    ("encoder_dense_2", 32, "relu"),
    ("encoder_dense_3", 16, "relu"),
    ("bottleneck", 3, "relu"),
    ("decoder_dense_1", 16, "relu"),
    ("decoder_dense_2", 32, "relu"),
    ("decoder_dense_3", 64, "relu"),
    ("reconstruction_output", 6, "linear"),
)

EXPECTED_TOTAL_PARAMS: int = 6217


@dataclass(frozen=True)
class LayerParamBreakdown:
    """Tek bir Dense katmanı için teorik parametre dağılımı."""

    layer_name: str
    in_features: int
    out_features: int
    activation: str
    weight_params: int
    bias_params: int
    total_params: int


def set_global_seed(seed: int = DEFAULT_RANDOM_STATE) -> None:
    """Python, NumPy ve TensorFlow rastgelelik tohumlarını sabitler."""
    keras.utils.set_random_seed(seed)


def calculate_theoretical_parameters(
    input_dim: int = INPUT_DIM,
    layer_spec: Sequence[Tuple[str, int, str]] = AUTOENCODER_LAYER_SPEC,
) -> Tuple[List[LayerParamBreakdown], int, int, int]:
    """Her Dense katmanının ağırlık, bias ve toplam parametre sayısını hesaplar.

    Formül (tam bağlantılı Dense katmanı):
        ağırlık_sayısı = giriş_nöron_sayısı * çıkış_nöron_sayısı
        bias_sayısı    = çıkış_nöron_sayısı
        katman_toplam  = ağırlık_sayısı + bias_sayısı
    """
    breakdowns: List[LayerParamBreakdown] = []
    prev_dim = input_dim
    total_weights = 0
    total_biases = 0

    for layer_name, units, activation in layer_spec:
        w_params = prev_dim * units
        b_params = units
        layer_total = w_params + b_params
        breakdowns.append(
            LayerParamBreakdown(
                layer_name=layer_name,
                in_features=prev_dim,
                out_features=units,
                activation=activation,
                weight_params=w_params,
                bias_params=b_params,
                total_params=layer_total,
            )
        )
        total_weights += w_params
        total_biases += b_params
        prev_dim = units

    grand_total = total_weights + total_biases
    return breakdowns, total_weights, total_biases, grand_total


def build_autoencoder(
    input_dim: int = INPUT_DIM,
    name: str = "industrial_autoencoder",
    seed: int | None = None,
) -> keras.Model:
    """Tanımlanan katman yapısına tam uyumlu Autoencoder modelini oluşturur.

    Mimari:
      - Giriş      : 6 nöron
      - Encoder    : Dense(64, relu) -> Dense(32, relu) -> Dense(16, relu)
      - Bottleneck : Dense(3, relu)
      - Decoder    : Dense(16, relu) -> Dense(32, relu) -> Dense(64, relu)
      - Çıkış      : Dense(6, linear)
    """
    if seed is not None:
        set_global_seed(seed)

    inputs = keras.Input(shape=(input_dim,), name="sensor_input")
    x = inputs

    for layer_name, units, activation in AUTOENCODER_LAYER_SPEC:
        x = layers.Dense(
            units=units,
            activation=activation,
            name=layer_name,
        )(x)

    model = keras.Model(inputs=inputs, outputs=x, name=name)
    return model


def extract_model_weights(model: keras.Model) -> List[np.ndarray]:
    """Modelin mevcut ağırlıklarının bağımsız (deep-copy) kopyasını döndürür."""
    return [np.array(w, copy=True) for w in model.get_weights()]


def copy_model_weights(source_model: keras.Model, target_model: keras.Model) -> None:
    """Kaynak modelin ağırlıklarını hedef modele bağımsız kopya olarak aktarır."""
    source_weights = extract_model_weights(source_model)
    target_weights = target_model.get_weights()

    if len(source_weights) != len(target_weights):
        raise ValueError(
            f"Ağırlık tensörü sayısı uyuşmuyor: kaynak={len(source_weights)}, "
            f"hedef={len(target_weights)}"
        )

    for idx, (sw, tw) in enumerate(zip(source_weights, target_weights)):
        if sw.shape != tw.shape:
            raise ValueError(
                f"Ağırlık tensörü #{idx} boyutları uyuşmuyor: "
                f"kaynak={sw.shape}, hedef={tw.shape}"
            )

    target_model.set_weights(source_weights)


def verify_identical_weights(
    models: Sequence[keras.Model],
    atol: float = 0.0,
) -> bool:
    """Verilen tüm modellerin ağırlıklarının birebir eşit olduğunu doğrular."""
    if len(models) < 2:
        return True

    reference_weights = models[0].get_weights()
    for model_idx, model in enumerate(models[1:], start=1):
        current_weights = model.get_weights()
        if len(current_weights) != len(reference_weights):
            return False
        for tensor_idx, (ref_w, cur_w) in enumerate(
            zip(reference_weights, current_weights)
        ):
            if ref_w.shape != cur_w.shape:
                return False
            if atol == 0.0:
                if not np.array_equal(ref_w, cur_w):
                    return False
            else:
                if not np.allclose(ref_w, cur_w, rtol=0.0, atol=atol):
                    return False
    return True


def create_identically_initialized_models(
    model_names: Sequence[str],
    input_dim: int = INPUT_DIM,
    seed: int = DEFAULT_RANDOM_STATE,
) -> Tuple[Dict[str, keras.Model], List[np.ndarray]]:
    """Aynı mimariye ve birebir aynı başlangıç ağırlıklarına sahip bağımsız modeller üretir.

    Önce sabit `seed` ile bir referans (şablon) model başlatılır, başlangıç ağırlıkları
    çıkarılır ve oluşturulan her bağımsız modele kopyalanır. Böylece farklı kayıp
    fonksiyonlarıyla yapılacak deneyler tamamen adil başlangıç koşullarına sahip olur.
    """
    if not model_names:
        raise ValueError("En az bir model adı belirtilmelidir.")

    set_global_seed(seed)
    template_model = build_autoencoder(
        input_dim=input_dim,
        name="autoencoder_weight_template",
        seed=seed,
    )
    initial_weights = extract_model_weights(template_model)

    models: Dict[str, keras.Model] = {}
    for name in model_names:
        model = build_autoencoder(input_dim=input_dim, name=name)
        model.set_weights([np.array(w, copy=True) for w in initial_weights])
        models[name] = model

    if not verify_identical_weights(list(models.values()), atol=0.0):
        raise RuntimeError(
            "Oluşturulan modellerin başlangıç ağırlıkları birebir eşit doğrulanamadı!"
        )

    return models, initial_weights


def validate_architecture(
    model: keras.Model,
    input_dim: int = INPUT_DIM,
    expected_total_params: int = EXPECTED_TOTAL_PARAMS,
) -> dict:
    """Model mimarisini, katman aktivasyonlarını ve parametre sayısını doğrular."""
    if model.input_shape != (None, input_dim):
        raise ValueError(
            f"Beklenen giriş boyutu (None, {input_dim}), bulunan: {model.input_shape}"
        )

    if model.output_shape != (None, input_dim):
        raise ValueError(
            f"Beklenen çıkış boyutu (None, {input_dim}), bulunan: {model.output_shape}"
        )

    dense_layers = [layer for layer in model.layers if isinstance(layer, layers.Dense)]
    if len(dense_layers) != len(AUTOENCODER_LAYER_SPEC):
        raise ValueError(
            f"Beklenen Dense katman sayısı {len(AUTOENCODER_LAYER_SPEC)}, "
            f"bulunan: {len(dense_layers)}"
        )

    breakdowns, total_weights, total_biases, theoretical_total = (
        calculate_theoretical_parameters(input_dim=input_dim)
    )

    for layer, (exp_name, exp_units, exp_act), bd in zip(
        dense_layers, AUTOENCODER_LAYER_SPEC, breakdowns
    ):
        actual_act = keras.activations.serialize(layer.activation)
        if layer.name != exp_name:
            raise ValueError(f"Katman adı uyuşmuyor: beklenen={exp_name}, bulunan={layer.name}")
        if layer.units != exp_units:
            raise ValueError(
                f"'{layer.name}' nöron sayısı uyuşmuyor: beklenen={exp_units}, bulunan={layer.units}"
            )
        if actual_act != exp_act:
            raise ValueError(
                f"'{layer.name}' aktivasyonu uyuşmuyor: beklenen={exp_act}, bulunan={actual_act}"
            )
        if layer.count_params() != bd.total_params:
            raise ValueError(
                f"'{layer.name}' parametre sayısı uyuşmuyor: "
                f"teorik={bd.total_params}, keras={layer.count_params()}"
            )

    # Kapsam dışı A-105 yapılandırmasına karşı açık doğrulama
    output_layer = dense_layers[-1]
    output_act = keras.activations.serialize(output_layer.activation)
    if output_layer.units == 2 or output_act == "softmax":
        raise ValueError(
            "Kapsam dışı A-105 yapılandırması (2 nöron / Softmax) tespit edildi!"
        )

    keras_total_params = int(model.count_params())
    if theoretical_total != expected_total_params or keras_total_params != theoretical_total:
        raise ValueError(
            f"Toplam parametre sayısı uyuşmuyor! Beklenen={expected_total_params}, "
            f"teorik={theoretical_total}, keras={keras_total_params}"
        )

    return {
        "input_shape": model.input_shape,
        "output_shape": model.output_shape,
        "dense_layer_count": len(dense_layers),
        "total_weight_params": total_weights,
        "total_bias_params": total_biases,
        "theoretical_total_params": theoretical_total,
        "keras_total_params": keras_total_params,
        "exact_match": keras_total_params == theoretical_total == expected_total_params,
        "a105_excluded": True,
        "layer_breakdowns": breakdowns,
    }


def get_model_summary_text(model: keras.Model) -> str:
    """`model.summary()` çıktısını metin olarak yakalar."""
    buffer = io.StringIO()
    model.summary(print_fn=lambda line: buffer.write(line + "\n"))
    return buffer.getvalue()


def print_architecture_report(model: keras.Model, report: dict) -> None:
    """Katman bazlı teorik parametre hesabını ve model özetini ekrana yazdırır."""
    print("=" * 84)
    print("FAZ 4 - AUTOENCODER MİMARİSİ VE PARAMETRE DOĞRULAMA RAPORU")
    print("=" * 84)
    print(f"Giriş boyutu   : {report['input_shape']} (6 sensör özelliği)")
    print(f"Çıkış boyutu   : {report['output_shape']} (6 yeniden oluşturulan sensör)")
    print(f"A-105 hariç    : {report['a105_excluded']} (çıkış: Dense(6, linear), Softmax değil)")
    print("-" * 84)
    print(
        f"{'Katman':<22} {'Giriş->Çıkış':<14} {'Aktivasyon':<10} "
        f"{'Ağırlık':>9} {'Bias':>7} {'Toplam':>9}"
    )
    print("-" * 84)
    for bd in report["layer_breakdowns"]:
        io_str = f"{bd.in_features} -> {bd.out_features}"
        print(
            f"{bd.layer_name:<22} {io_str:<14} {bd.activation:<10} "
            f"{bd.weight_params:>9} {bd.bias_params:>7} {bd.total_params:>9}"
        )
    print("-" * 84)
    print(
        f"{'TOPLAM (Teorik)':<48} "
        f"{report['total_weight_params']:>9} {report['total_bias_params']:>7} "
        f"{report['theoretical_total_params']:>9}"
    )
    print(f"Keras model.count_params() : {report['keras_total_params']}")
    print(f"Birebir eşleşme            : {report['exact_match']}")
    print("-" * 84)
    print("Keras model.summary() Çıktısı:")
    print(get_model_summary_text(model).rstrip())
    print("=" * 84)


def main() -> None:
    """Komut satırından Autoencoder mimarisini, parametre sayısını ve ağırlık kopyalamayı doğrular."""
    models, _ = create_identically_initialized_models(
        model_names=("autoencoder_mse", "autoencoder_mae", "autoencoder_huber"),
        input_dim=INPUT_DIM,
        seed=DEFAULT_RANDOM_STATE,
    )

    sample_model = models["autoencoder_mse"]
    report = validate_architecture(sample_model)
    print_architecture_report(sample_model, report)

    equal_weights = verify_identical_weights(list(models.values()), atol=0.0)
    print(
        "Eşit Başlangıç Ağırlığı Doğrulaması (MSE == MAE == Huber): "
        f"{'BAŞARILI (birebir eşit)' if equal_weights else 'BAŞARISIZ'}"
    )
    if not equal_weights:
        raise RuntimeError("Başlangıç ağırlıkları eşit değil!")


if __name__ == "__main__":
    main()
