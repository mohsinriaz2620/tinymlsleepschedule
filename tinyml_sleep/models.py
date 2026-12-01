"""Compact quantile model definitions and fully-integer TFLite export helpers."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ModelCost:
    parameter_count: int
    macs_per_inference: int
    baseline_parameter_count: int
    baseline_macs_per_inference: int

    @property
    def parameter_reduction(self) -> float:
        return 1 - self.parameter_count / self.baseline_parameter_count

    @property
    def mac_reduction(self) -> float:
        return 1 - self.macs_per_inference / self.baseline_macs_per_inference


def model_cost(
    architecture: str,
    lookback: int,
    features: int = 1,
    width: int = 8,
    kernel_size: int = 3,
    dilations: Sequence[int] = (1, 2),
    baseline_lstm_width: int = 50,
) -> ModelCost:
    """Estimate trainable parameters and dense/conv MACs for compact models.

    The baseline is a one-layer LSTM plus scalar Dense head, matching the
    common input-feature/sequence-length configuration of this project.
    """
    if lookback < 1 or features < 1 or width < 1 or baseline_lstm_width < 1:
        raise ValueError("lookback, features, and model widths must be positive")
    if architecture == "tcn":
        if kernel_size < 1 or not dilations or any(d < 1 for d in dilations):
            raise ValueError("TCN kernel size and dilation values must be positive")
        channels = features
        parameters = 0
        macs = 0
        for _dilation in dilations:
            parameters += kernel_size * channels * width + width
            macs += lookback * kernel_size * channels * width
            channels = width
        parameters += width + 1
        macs += width
    elif architecture == "gru":
        # Keras GRU reset_after=True has two bias vectors for each of 3 gates.
        parameters = 3 * width * (features + width + 2) + width + 1
        macs = lookback * 3 * width * (features + width) + width
    else:
        raise ValueError("architecture must be 'tcn' or 'gru'")
    baseline_parameters = (
        4 * baseline_lstm_width * (features + baseline_lstm_width + 1)
        + baseline_lstm_width
        + 1
    )
    baseline_macs = (
        lookback
        * 4
        * baseline_lstm_width
        * (features + baseline_lstm_width)
        + baseline_lstm_width
    )
    return ModelCost(parameters, macs, baseline_parameters, baseline_macs)


def make_windows(iats: Sequence[float], lookback: int) -> tuple[list[list[float]], list[float]]:
    """Create next-IAT supervised examples from a sequence of positive IATs."""
    if lookback < 1:
        raise ValueError("lookback must be at least one")
    if any(not math.isfinite(value) or value <= 0 for value in iats):
        raise ValueError("inter-arrival times must be finite and positive")
    windows = [list(iats[i - lookback : i]) for i in range(lookback, len(iats))]
    targets = list(iats[lookback:])
    if not windows:
        raise ValueError("at least lookback + 1 inter-arrival times are required")
    return windows, targets


def _tensorflow():
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow is required for neural-model training and TFLite export; "
            "install tensorflow==2.20.0"
        ) from error
    return tf


def build_quantile_model(
    architecture: str,
    lookback: int,
    quantile: float = 0.1,
    features: int = 1,
    width: int = 8,
    kernel_size: int = 3,
    dilations: Sequence[int] = (1, 2),
):
    """Build and compile a compact TCN or GRU trained with pinball loss."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between zero and one")
    if lookback < 1 or features < 1 or width < 1:
        raise ValueError("lookback, features, and width must be positive")
    tf = _tensorflow()
    inputs = tf.keras.Input(shape=(lookback, features))
    if architecture == "tcn":
        if kernel_size < 1 or not dilations or any(d < 1 for d in dilations):
            raise ValueError("TCN kernel size and dilation values must be positive")
        x = inputs
        for dilation in dilations:
            x = tf.keras.layers.Conv1D(
                width,
                kernel_size,
                padding="causal",
                dilation_rate=dilation,
                activation="relu",
            )(x)
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
    elif architecture == "gru":
        x = tf.keras.layers.GRU(width, reset_after=True)(inputs)
    else:
        raise ValueError("architecture must be 'tcn' or 'gru'")
    outputs = tf.keras.layers.Dense(1, activation="relu")(x)
    model = tf.keras.Model(inputs, outputs)

    def loss(actual, predicted):
        error = actual - predicted
        return tf.reduce_mean(
            tf.maximum(quantile * error, (quantile - 1) * error)
        )

    model.compile(optimizer="adam", loss=loss)
    return model


def export_int8_tflite(model, output_path: str | Path, representative_windows: Iterable):
    """Convert a trained Keras model to full-integer, int8-input/output TFLite."""
    import numpy as np

    tf = _tensorflow()

    def representative_dataset():
        for window in representative_windows:
            input_shape = tuple(int(dimension) for dimension in model.input_shape[1:])
            sample = np.asarray(window, dtype=np.float32).reshape((1, *input_shape))
            yield [sample]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    model_bytes = converter.convert()
    Path(output_path).write_bytes(model_bytes)
    return model_bytes


def write_tflm_header(model_path: str | Path, header_path: str | Path, symbol: str = "model"):
    """Write a TFLite flatbuffer as a C byte array for embedding with TFLM."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError("symbol must be a valid C identifier")
    model = Path(model_path).read_bytes()
    values = ", ".join(f"0x{byte:02x}" for byte in model)
    header = (
        "#pragma once\n#include <cstdint>\n\n"
        f"alignas(16) const unsigned char {symbol}[] = {{{values}}};\n"
        f"const unsigned int {symbol}_len = {len(model)};\n"
    )
    Path(header_path).write_text(header, encoding="utf-8")


class TFLiteForecaster:
    """Adapt a fully-integer single-feature TFLite model to the scheduler API."""

    def __init__(self, model_path: str | Path, lookback: int):
        if lookback < 1:
            raise ValueError("lookback must be at least one")
        self.lookback = lookback
        self.interpreter = _tensorflow().lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        if self.input["dtype"] != "int8" or self.output["dtype"] != "int8":
            raise ValueError("model must use int8 input and output tensors")

    def predict(self, history: Sequence[float]) -> float:
        import numpy as np

        if len(history) < self.lookback:
            raise ValueError(f"at least {self.lookback} observed IATs are required")
        scale, zero_point = self.input["quantization"]
        if scale <= 0:
            raise ValueError("model input has an invalid quantization scale")
        values = np.asarray(history[-self.lookback :], dtype=np.float32).reshape(
            self.input["shape"]
        )
        quantized = np.clip(
            np.rint(values / scale + zero_point), -128, 127
        ).astype(np.int8)
        self.interpreter.set_tensor(self.input["index"], quantized)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output["index"])
        out_scale, out_zero_point = self.output["quantization"]
        return max(0.0, (int(output.flat[0]) - out_zero_point) * out_scale)
