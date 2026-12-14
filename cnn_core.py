from __future__ import annotations





# ===== activations.py =====
"""
Activation functions used across the project.

Every activation follows a minimal interface with `forward` and `backward`
methods. They operate on batches of inputs represented as NumPy arrays.
"""


import numpy as np


class Activation:
    """Base helper implementing the minimal protocol."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Sigmoid(Activation):
    def __init__(self) -> None:
        self._cache: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        activated = 1.0 / (1.0 + np.exp(-x))
        self._cache = activated
        return activated

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("Sigmoid.backward called before forward.")
        derivative = self._cache * (1.0 - self._cache)
        return grad_output * derivative


class ReLU(Activation):
    def __init__(self) -> None:
        self._cache: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        activated = np.maximum(0.0, x)
        self._cache = x
        return activated

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("ReLU.backward called before forward.")
        mask = (self._cache > 0).astype(self._cache.dtype)
        return grad_output * mask


class Tanh(Activation):
    def __init__(self) -> None:
        self._cache: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        activated = np.tanh(x)
        self._cache = activated
        return activated

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("Tanh.backward called before forward.")
        derivative = 1.0 - np.square(self._cache)
        return grad_output * derivative


class Softmax(Activation):
    def __init__(self) -> None:
        self._cache: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        shifted = x - np.max(x, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self._cache = probabilities
        return probabilities

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("Softmax.backward called before forward.")
        grad_input = np.empty_like(grad_output)
        for i, (probs, grad) in enumerate(zip(self._cache, grad_output, strict=True)):
            jacobian = np.diag(probs) - np.outer(probs, probs)
            grad_input[i] = jacobian @ grad
        return grad_input

# ===== losses.py =====
"""
Loss functions compatible with the NumPy training loop.
"""


import numpy as np


class Loss:
    def forward(self, prediction: np.ndarray, target: np.ndarray) -> float:
        raise NotImplementedError

    def backward(self, prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class MeanSquaredError(Loss):
    def forward(self, prediction: np.ndarray, target: np.ndarray) -> float:
        diff = prediction - target
        return float(np.mean(np.sum(np.square(diff), axis=1)))

    def backward(self, prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
        batch_size = prediction.shape[0]
        return (2.0 / batch_size) * (prediction - target)


class CrossEntropyLoss(Loss):
    def forward(self, prediction: np.ndarray, target: np.ndarray) -> float:
        batch_indices = np.arange(target.shape[0])
        clipped = np.clip(prediction, 1e-12, 1.0)
        log_likelihood = -np.log(clipped[batch_indices, target.astype(int)])
        return float(np.mean(log_likelihood))

    def backward(self, prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
        batch_size, num_classes = prediction.shape
        clipped = np.clip(prediction, 1e-12, 1.0)
        grad = np.zeros_like(prediction)
        grad[np.arange(batch_size), target.astype(int)] = 1.0
        return -(grad - clipped) / batch_size

# ===== metrics.py =====
"""
Evaluation helpers for classification performance.
"""


import numpy as np


def accuracy(predictions: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean(predictions == targets))


def confusion_matrix(predictions: np.ndarray, targets: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(targets, predictions, strict=True):
        matrix[int(true), int(pred)] += 1
    return matrix

# ===== layers.py =====
"""
Core layer implementations for the NumPy-based CNN.
"""


from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


Array = np.ndarray


def _adam_update(
    param: Array,
    grad: Array,
    m: Array,
    v: Array,
    step_num: int,
    learning_rate: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> None:
    """Apply an in-place Adam parameter update."""
    m[:] = beta1 * m + (1.0 - beta1) * grad
    v[:] = beta2 * v + (1.0 - beta2) * (grad * grad)
    m_hat = m / (1.0 - beta1**step_num)
    v_hat = v / (1.0 - beta2**step_num)
    param -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)


class Linear:
    def __init__(
        self,
        in_features: int,
        out_features: int,
        learning_rate: float,
        regularisation: Literal["l1", "l2", "elastic", None] = None,
        reg_strength: tuple[float, float] | None = None,
    ) -> None:
        limit = np.sqrt(6.0 / (in_features + out_features))
        self.weights = np.random.uniform(-limit, limit, (out_features, in_features))
        self.bias = np.zeros(out_features)
        self.learning_rate = learning_rate
        self.regularisation = regularisation
        self.reg_strength = reg_strength or (0.0, 0.0)
        self._cache_inputs: Array | None = None
        self._cache_grad: Array | None = None
        self._t = 0
        self._m_w = np.zeros_like(self.weights)
        self._v_w = np.zeros_like(self.weights)
        self._m_b = np.zeros_like(self.bias)
        self._v_b = np.zeros_like(self.bias)

    def forward(self, x: Array) -> Array:
        self._cache_inputs = x
        return x @ self.weights.T + self.bias

    def backward(self, grad_output: Array) -> Array:
        if self._cache_inputs is None:
            raise RuntimeError("Linear.backward called before forward.")
        self._cache_grad = grad_output
        grad_input = grad_output @ self.weights
        return grad_input

    def step(self) -> None:
        if self._cache_inputs is None or self._cache_grad is None:
            raise RuntimeError("Linear.step called before forward/backward.")
        grad_w = self._cache_grad.T @ self._cache_inputs / self._cache_inputs.shape[0]
        grad_b = np.mean(self._cache_grad, axis=0)

        if self.regularisation == "l2":
            grad_w += self.reg_strength[1] * self.weights
        elif self.regularisation == "l1":
            grad_w += self.reg_strength[0] * np.sign(self.weights)
        elif self.regularisation == "elastic":
            grad_w += (
                self.reg_strength[0] * np.sign(self.weights)
                + self.reg_strength[1] * self.weights
            )

        self._t += 1
        _adam_update(self.weights, grad_w, self._m_w, self._v_w, self._t, self.learning_rate)
        _adam_update(self.bias, grad_b, self._m_b, self._v_b, self._t, self.learning_rate)


class Flatten:
    def __init__(self) -> None:
        self._from_shape: tuple[int, ...] | None = None

    def forward(self, x: Array) -> Array:
        self._from_shape = x.shape[1:]
        return x.reshape(x.shape[0], -1)

    def backward(self, grad_output: Array) -> Array:
        if self._from_shape is None:
            raise RuntimeError("Flatten.backward called before forward.")
        return grad_output.reshape((grad_output.shape[0],) + self._from_shape)

    def step(self) -> None:
        """Flatten has no trainable parameters."""


class MaxPool2d:
    """2D max-pooling layer over (N, C, H, W) feature maps."""

    def __init__(self, pool_size: int = 2, stride: int | None = None) -> None:
        self.pool_size = pool_size
        self.stride = stride or pool_size
        self._cache_input_shape: tuple[int, ...] | None = None
        self._cache_argmax: Array | None = None

    def output_dim(self, input_dim: int) -> int:
        return ((input_dim - self.pool_size) // self.stride) + 1

    def forward(self, x: Array) -> Array:
        b, c, h, w = x.shape
        out_h = ((h - self.pool_size) // self.stride) + 1
        out_w = ((w - self.pool_size) // self.stride) + 1
        windows = sliding_window_view(x, (self.pool_size, self.pool_size), axis=(2, 3))
        windows = windows[:, :, :: self.stride, :: self.stride, :, :][:, :, :out_h, :out_w, :, :]
        flat = windows.reshape(b, c, out_h, out_w, -1)
        argmax = np.argmax(flat, axis=-1)
        self._cache_input_shape = x.shape
        self._cache_argmax = argmax
        return np.take_along_axis(flat, argmax[..., None], axis=-1).squeeze(-1)

    def backward(self, grad_output: Array) -> Array:
        if self._cache_input_shape is None or self._cache_argmax is None:
            raise RuntimeError("MaxPool2d.backward called before forward.")
        b, c, h, w = self._cache_input_shape
        _, _, out_h, out_w = grad_output.shape
        grad_input = np.zeros((b, c, h, w), dtype=grad_output.dtype)
        for kh in range(self.pool_size):
            h_end = kh + out_h * self.stride
            for kw in range(self.pool_size):
                w_end = kw + out_w * self.stride
                mask = self._cache_argmax == (kh * self.pool_size + kw)
                grad_input[:, :, kh : h_end : self.stride, kw : w_end : self.stride] += (
                    grad_output * mask
                )
        return grad_input

    def step(self) -> None:
        """MaxPool2d has no trainable parameters."""


class Convolution:
    def __init__(
        self,
        filter_size: int,
        num_filters: int,
        in_channels: int,
        input_dim: int,
        dilation: int = 1,
        learning_rate: float = 0.002,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        self.filter_size = filter_size
        self.num_filters = num_filters
        self.in_channels = in_channels
        self.dilation = dilation
        self.learning_rate = learning_rate
        self.stride = stride
        self.padding = padding
        std = np.sqrt(2.0 / (in_channels * filter_size * filter_size))
        self.filters = np.random.normal(
            0.0, std, (num_filters, in_channels, filter_size, filter_size)
        )
        self.bias = np.zeros(num_filters)
        self._input_dim = input_dim
        self.feature_map_dim = int(
            ((input_dim + 2 * padding - self.effective_filter_size) / stride) + 1
        )
        self._cache_input_shape: tuple[int, ...] | None = None
        self._cache_cols: Array | None = None
        self._cache_grad: Array | None = None
        self._cache_grad_bias: Array | None = None
        self._t = 0
        self._m_f = np.zeros_like(self.filters)
        self._v_f = np.zeros_like(self.filters)
        self._m_b = np.zeros_like(self.bias)
        self._v_b = np.zeros_like(self.bias)

    @property
    def effective_filter_size(self) -> int:
        return self.filter_size + (self.filter_size - 1) * (self.dilation - 1)

    def _pad(self, x: Array) -> Array:
        if self.padding == 0:
            return x
        return np.pad(
            x,
            ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
            mode="constant",
        )

    def forward(self, x: Array) -> Array:
        padded = self._pad(x)
        b = padded.shape[0]
        eff = self.effective_filter_size
        out_dim = self.feature_map_dim
        windows = sliding_window_view(padded, (eff, eff), axis=(2, 3))
        windows = windows[
            :, :, :: self.stride, :: self.stride, :: self.dilation, :: self.dilation
        ][:, :, :out_dim, :out_dim, :, :]
        cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(
            b * out_dim * out_dim, self.in_channels * self.filter_size * self.filter_size
        )
        w_flat = self.filters.reshape(self.num_filters, -1)
        out = (cols @ w_flat.T + self.bias).reshape(b, out_dim, out_dim, self.num_filters)
        self._cache_input_shape = padded.shape
        self._cache_cols = cols
        return out.transpose(0, 3, 1, 2)

    def backward(self, grad_output: Array) -> Array:
        if self._cache_input_shape is None or self._cache_cols is None:
            raise RuntimeError("Convolution.backward called before forward.")

        batch_size = grad_output.shape[0]
        out_dim = self.feature_map_dim
        dout = grad_output.transpose(0, 2, 3, 1).reshape(
            batch_size * out_dim * out_dim, self.num_filters
        )
        self._cache_grad = (dout.T @ self._cache_cols).reshape(self.filters.shape) / batch_size
        self._cache_grad_bias = np.sum(dout, axis=0) / batch_size

        w_flat = self.filters.reshape(self.num_filters, -1)
        grad_windows = (dout @ w_flat).reshape(
            batch_size, out_dim, out_dim, self.in_channels, self.filter_size, self.filter_size
        ).transpose(0, 3, 1, 2, 4, 5)
        gradient_input = np.zeros(self._cache_input_shape, dtype=grad_output.dtype)
        for k in range(self.filter_size):
            h_start = k * self.dilation
            h_end = h_start + out_dim * self.stride
            for l in range(self.filter_size):
                w_start = l * self.dilation
                w_end = w_start + out_dim * self.stride
                gradient_input[
                    :, :, h_start : h_end : self.stride, w_start : w_end : self.stride
                ] += grad_windows[:, :, :, :, k, l]

        if self.padding == 0:
            return gradient_input
        return gradient_input[
            :,
            :,
            self.padding : gradient_input.shape[2] - self.padding,
            self.padding : gradient_input.shape[3] - self.padding,
        ]

    def step(self) -> None:
        if self._cache_grad is None or self._cache_grad_bias is None:
            raise RuntimeError("Convolution.step called before backward.")
        self._t += 1
        _adam_update(self.filters, self._cache_grad, self._m_f, self._v_f, self._t, self.learning_rate)
        _adam_update(self.bias, self._cache_grad_bias, self._m_b, self._v_b, self._t, self.learning_rate)

# ===== mlp.py =====
"""
Fully-connected network used as the classifier head for the CNN.
"""


from typing import Sequence

import numpy as np



ActivationKey = str


def _make_dense_activation(key: ActivationKey):
    match key.lower():
        case "relu" | "r":
            return ReLU()
        case "sigmoid" | "s":
            return Sigmoid()
        case "tanh" | "t":
            return Tanh()
        case "softmax":
            return Softmax()
        case _:
            raise ValueError(f"Unsupported activation key: {key!r}")


class MLP:
    def __init__(
        self,
        input_dim: int,
        layer_sizes: Sequence[int],
        activations: Sequence[ActivationKey],
        learning_rate: float,
        regularisation: str | None = None,
        reg_strength: tuple[float, float] | None = None,
    ) -> None:
        if len(layer_sizes) == 0:
            raise ValueError("layer_sizes must contain at least one value.")
        if len(activations) != len(layer_sizes):
            raise ValueError("activations must match the number of layers.")

        self.linear_layers: list[Linear] = []
        self.activations = []
        prev_dim = input_dim
        for size, act in zip(layer_sizes, activations, strict=True):
            linear = Linear(
                prev_dim,
                size,
                learning_rate=learning_rate,
                regularisation=regularisation,
                reg_strength=reg_strength,
            )
            self.linear_layers.append(linear)
            self.activations.append(_make_dense_activation(act))
            prev_dim = size

        self._last_activation = (
            isinstance(self.activations[-1], Softmax) if self.activations else False
        )
        self._cache_outputs: list[np.ndarray] = []

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache_outputs = []
        out = x
        for linear, activation in zip(self.linear_layers, self.activations, strict=True):
            out = linear.forward(out)
            out = activation.forward(out)
            self._cache_outputs.append(out)
        return out

    def backward(self, grad_output: np.ndarray, skip_last_softmax: bool = False) -> np.ndarray:
        grad = grad_output
        num_layers = len(self.linear_layers)
        for idx, (linear, activation) in enumerate(
            zip(reversed(self.linear_layers), reversed(self.activations), strict=True)
        ):
            if not (idx == 0 and skip_last_softmax and self._last_activation):
                grad = activation.backward(grad)
            grad = linear.backward(grad)
        return grad

    def step(self) -> None:
        for linear in self.linear_layers:
            linear.step()

# ===== model.py =====
"""
High level CNN classifier composed of convolutional and dense layers.
"""


from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from tqdm import tqdm



ActivationKey = str


def _make_conv_activation(key: ActivationKey):
    match key.lower():
        case "relu" | "r":
            return ReLU()
        case "sigmoid" | "s":
            return Sigmoid()
        case "tanh" | "t":
            return Tanh()
        case _:
            raise ValueError(f"Unsupported activation key for CNN: {key!r}")


@dataclass
class TrainingHistory:
    train_loss: list[float]
    val_loss: list[float]
    train_accuracy: list[float]
    val_accuracy: list[float]


class CNNClassifier:
    def __init__(
        self,
        input_dim: int,
        input_channels: int,
        conv_filter_sizes: Sequence[int],
        conv_num_filters: Sequence[int],
        conv_strides: Sequence[int],
        conv_activations: Sequence[ActivationKey],
        mlp_hidden_layers: Sequence[int],
        mlp_activations: Sequence[ActivationKey],
        learning_rate: float = 0.001,
        loss: Loss | None = None,
        conv_paddings: Sequence[int] | None = None,
        pool_sizes: Sequence[int | None] | None = None,
    ) -> None:
        paddings = conv_paddings or (0,) * len(conv_filter_sizes)
        pools = pool_sizes or (None,) * len(conv_filter_sizes)
        if not (
            len(conv_filter_sizes)
            == len(conv_num_filters)
            == len(conv_strides)
            == len(conv_activations)
            == len(paddings)
            == len(pools)
        ):
            raise ValueError("Convolutional layer configuration lengths do not match.")

        self.conv_layers: list[object] = []
        current_channels = input_channels
        current_dim = input_dim
        for filter_size, num_filters, stride, activation, padding, pool_size in zip(
            conv_filter_sizes,
            conv_num_filters,
            conv_strides,
            conv_activations,
            paddings,
            pools,
            strict=True,
        ):
            conv = Convolution(
                filter_size=filter_size,
                num_filters=num_filters,
                in_channels=current_channels,
                input_dim=current_dim,
                stride=stride,
                padding=padding,
                learning_rate=learning_rate,
            )
            self.conv_layers.append(conv)
            self.conv_layers.append(_make_conv_activation(activation))
            current_channels = num_filters
            current_dim = conv.feature_map_dim
            if pool_size is not None and pool_size > 1:
                pool = MaxPool2d(pool_size=pool_size)
                self.conv_layers.append(pool)
                current_dim = pool.output_dim(current_dim)

        self.conv_layers.append(Flatten())
        mlp_input_dim = current_dim * current_dim * current_channels

        self.mlp = MLP(
            input_dim=mlp_input_dim,
            layer_sizes=mlp_hidden_layers,
            activations=mlp_activations,
            learning_rate=learning_rate,
        )
        self.loss_fn = loss or CrossEntropyLoss()

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x
        for layer in self.conv_layers:
            out = layer.forward(out)
        return self.mlp.forward(out)

    def backward(self, grad_output: np.ndarray) -> None:
        skip_last_softmax = isinstance(self.loss_fn, CrossEntropyLoss)
        grad = self.mlp.backward(grad_output, skip_last_softmax=skip_last_softmax)
        for layer in reversed(self.conv_layers):
            grad = layer.backward(grad)

    def step(self) -> None:
        for layer in self.conv_layers:
            if hasattr(layer, "step"):
                layer.step()
        self.mlp.step()

    def predict(self, x: np.ndarray) -> np.ndarray:
        probs = self.forward(x)
        return np.argmax(probs, axis=1)

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        probs = self.forward(x)
        preds = np.argmax(probs, axis=1)
        return self.loss_fn.forward(probs, y), accuracy(preds, y)

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int,
        batch_size: int,
        verbose: bool = True,
    ) -> TrainingHistory:
        history = TrainingHistory([], [], [], [])
        num_batches = int(np.ceil(len(x_train) / batch_size))

        for epoch in range(epochs):
            indices = np.random.permutation(len(x_train))
            x_train_shuffled = x_train[indices]
            y_train_shuffled = y_train[indices]

            iterator: Iterable = range(num_batches)
            if verbose:
                iterator = tqdm(iterator, desc=f"Epoch {epoch + 1}/{epochs}", unit="batch")

            for batch_idx in iterator:
                start = batch_idx * batch_size
                end = min(len(x_train), start + batch_size)
                inputs = x_train_shuffled[start:end]
                targets = y_train_shuffled[start:end]
                outputs = self.forward(inputs)
                loss_value = self.loss_fn.forward(outputs, targets)
                grad_output = self.loss_fn.backward(outputs, targets)
                self.backward(grad_output)
                self.step()

                if verbose and isinstance(iterator, tqdm):
                    iterator.set_postfix({"loss": f"{loss_value:.4f}"})

            train_loss, train_acc = self.evaluate(x_train, y_train)
            val_loss, val_acc = self.evaluate(x_val, y_val)
            history.train_loss.append(train_loss)
            history.train_accuracy.append(train_acc)
            history.val_loss.append(val_loss)
            history.val_accuracy.append(val_acc)

        return history

# ===== data.py =====
"""
Data utilities for loading image datasets stored on disk.
"""


import random
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
from PIL import Image


def load_image_folder(
    root: str | Path,
    image_size: Tuple[int, int] = (28, 28),
    limit_per_class: int | None = None,
    to_grayscale: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load images arranged as `root/class_name/*.png`.

    Returns
    -------
    images : np.ndarray
        Array shaped `(n_samples, channels, height, width)` with values in [0, 1].
    labels : np.ndarray
        Label indices as integers.
    class_names : list[str]
        Ordered class names matching the label indices.
    """

    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset folder {root_path} does not exist.")

    class_names = sorted(
        [p.name for p in root_path.iterdir() if p.is_dir()],
        key=lambda name: name.lower(),
    )
    if not class_names:
        raise ValueError(f"No class subfolders found in {root_path}.")

    images: list[np.ndarray] = []
    labels: list[int] = []
    channels = 1 if to_grayscale else 3

    for label_idx, class_name in enumerate(class_names):
        class_folder = root_path / class_name
        image_paths = sorted(class_folder.glob("*"))
        if limit_per_class is not None:
            image_paths = image_paths[:limit_per_class]
        for path in image_paths:
            with Image.open(path) as img:
                if to_grayscale:
                    img = img.convert("L")
                else:
                    img = img.convert("RGB")
                img = img.resize(image_size)
                arr = np.asarray(img, dtype=np.float32) / 255.0
                if to_grayscale:
                    arr = arr[np.newaxis, :, :]
                else:
                    arr = arr.transpose(2, 0, 1)
                images.append(arr)
                labels.append(label_idx)

    if not images:
        raise ValueError(f"No images found in {root_path}.")
    images_np = np.stack(images, axis=0)
    labels_np = np.asarray(labels, dtype=np.int32)
    return images_np, labels_np, class_names


def train_test_split(
    x: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")
    indices = list(range(len(x)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    split = int(len(indices) * train_ratio)
    train_idx = indices[:split]
    test_idx = indices[split:]
    return (
        x[train_idx],
        x[test_idx],
        y[train_idx],
        y[test_idx],
    )

# ---------------------------------------------------------------------------
