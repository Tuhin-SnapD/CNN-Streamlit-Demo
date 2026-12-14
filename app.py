"""Streamlit demo for the CNN From Scratch (Pure NumPy) model.

The network code in ``cnn_core.py`` is the repository's own model code
(``src/cnn_from_scratch``) copied verbatim, and ``trained_model.npz`` holds the
weights trained by that code: the same architecture and settings as the
repository, 97.17% on the held-out digits.

Three tabs: draw or upload a digit and see the prediction with probabilities,
browse the held-out test digits with their true labels, and retrain the network
from scratch with live per-epoch progress.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from cnn_core import CNNClassifier, accuracy, confusion_matrix, train_test_split

try:  # the maintained fork of the drawing component; absent on some hosts
    from streamlit_drawable_canvas import st_canvas

    CANVAS_AVAILABLE = True
except Exception:  # pragma: no cover - depends on the host's Streamlit build
    CANVAS_AVAILABLE = False

NUM_CLASSES = 10
ASSET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model.npz")


@st.cache_resource(show_spinner="Loading the trained network…")
def load_bundle():
    bundle = np.load(ASSET_PATH)
    return {key: bundle[key] for key in bundle.files}


def build_model(learning_rate: float = 0.003) -> CNNClassifier:
    """The repository's architecture and settings."""
    return CNNClassifier(
        input_dim=28,
        input_channels=1,
        conv_filter_sizes=(3, 3),
        conv_num_filters=(16, 32),
        conv_strides=(1, 1),
        conv_paddings=(1, 1),
        pool_sizes=(2, 2),
        conv_activations=("relu", "relu"),
        mlp_hidden_layers=(64, NUM_CLASSES),
        mlp_activations=("relu", "softmax"),
        learning_rate=learning_rate,
    )


def load_weights(model: CNNClassifier, bundle: dict) -> CNNClassifier:
    for index, layer in enumerate(model.conv_layers):
        if hasattr(layer, "filters"):
            layer.filters = bundle[f"conv{index}_filters"].astype(np.float64)
            layer.bias = bundle[f"conv{index}_bias"].astype(np.float64)
    for index, linear in enumerate(model.mlp.linear_layers):
        linear.weights = bundle[f"fc{index}_weights"].astype(np.float64)
        linear.bias = bundle[f"fc{index}_bias"].astype(np.float64)
    return model


@st.cache_resource(show_spinner="Scoring the shipped weights on the held-out digits…")
def load_state():
    bundle = load_bundle()
    images = bundle["images"]
    labels = bundle["labels"].astype(np.int32)
    x_all = images.astype(np.float32) / 255.0
    x_train, x_val, y_train, y_val = train_test_split(x_all, labels, train_ratio=0.8, seed=42)
    model = load_weights(build_model(), bundle)
    val_loss, val_acc = model.evaluate(x_val, y_val)
    return {
        "bundle": bundle,
        "model": model,
        "x_train": x_train,
        "x_val": x_val,
        "y_train": y_train,
        "y_val": y_val,
        "val_loss": val_loss,
        "val_acc": val_acc,
    }


def preprocess_digit(image) -> np.ndarray | None:
    """Turn a sketch or uploaded picture into a (1, 1, 28, 28) MNIST-style array."""
    if image is None:
        return None
    if isinstance(image, dict):
        image = image.get("composite") or image.get("image")
    if image is None:
        return None
    if isinstance(image, str):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        array = np.asarray(image)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        if array.ndim == 2:
            image = Image.fromarray(array, mode="L")
        else:
            image = Image.fromarray(array[:, :, :3] if array.shape[2] >= 3 else array[:, :, 0])
    image = image.convert("RGBA")
    canvas = Image.new("RGBA", image.size, (0, 0, 0, 255))
    gray = np.asarray(Image.alpha_composite(canvas, image).convert("L")).astype(np.float32)
    if gray.mean() > 127:  # dark strokes on a light canvas
        gray = 255.0 - gray
    gray[gray < 30] = 0.0  # drop paper noise and canvas texture
    rows, cols = np.nonzero(gray)
    if rows.size == 0:
        return None
    crop = gray[rows.min(): rows.max() + 1, cols.min(): cols.max() + 1]
    height, width = crop.shape
    scale = 20.0 / max(height, width)  # MNIST digits live in a 20x20 box
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))
    digit = np.asarray(
        Image.fromarray(crop.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    ).astype(np.float32)
    frame = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    frame[top: top + new_h, left: left + new_w] = digit
    total = frame.sum()
    if total > 0:  # centre the digit on its centre of mass
        grid_y, grid_x = np.mgrid[0:28, 0:28]
        shift_y = int(round(13.5 - (frame * grid_y).sum() / total))
        shift_x = int(round(13.5 - (frame * grid_x).sum() / total))
        frame = np.roll(np.roll(frame, shift_y, axis=0), shift_x, axis=1)
    return (frame / 255.0).reshape(1, 1, 28, 28)


def preview(frame: np.ndarray) -> Image.Image:
    pixels = np.clip(frame.reshape(28, 28) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="L").resize((224, 224), Image.NEAREST)


def classify(model: CNNClassifier, array: np.ndarray):
    probabilities = model.forward(array)[0]
    best = int(np.argmax(probabilities))
    return probabilities, best, float(probabilities[best])


def show_prediction(model: CNNClassifier, array: np.ndarray) -> None:
    probabilities, best, confidence = classify(model, array)
    left, right = st.columns([1, 2])
    with left:
        st.image(preview(array), caption="What the network sees (28×28)", width=180)
    with right:
        st.metric("Prediction", str(best), f"{confidence * 100:.1f}% confident")
        st.bar_chart(
            {"probability": probabilities},
            x_label="digit",
            y_label="probability",
            height=260,
        )
        ranking = np.argsort(probabilities)[::-1][:3]
        st.caption(
            "Top three: "
            + ", ".join(f"{int(d)} ({probabilities[d] * 100:.1f}%)" for d in ranking)
        )


def main() -> None:
    st.set_page_config(page_title="CNN From Scratch — live demo", page_icon="🔢", layout="wide")
    state = load_state()

    st.title("CNN From Scratch, running live")
    st.write(
        "A convolutional network written in plain NumPy: every convolution, pooling "
        "step, gradient and Adam update is the repository's own code, with no deep "
        "learning framework involved. The weights below are the ones that code "
        f"trained, scoring **{state['val_acc'] * 100:.2f}%** on the "
        f"{len(state['y_val'])} held-out digits."
    )

    draw_tab, browse_tab, train_tab = st.tabs(
        ["Draw or upload a digit", "Held-out test digits", "Retrain from scratch"]
    )

    with draw_tab:
        st.subheader("Try a digit")
        left, right = st.columns(2)
        array = None
        with left:
            if CANVAS_AVAILABLE:
                st.caption("Draw a digit with the mouse or a finger.")
                canvas = st_canvas(
                    fill_color="rgba(0, 0, 0, 1)",
                    stroke_width=18,
                    stroke_color="#FFFFFF",
                    background_color="#000000",
                    height=280,
                    width=280,
                    drawing_mode="freedraw",
                    key="digit_canvas",
                )
                if canvas is not None and canvas.image_data is not None:
                    if np.asarray(canvas.image_data)[:, :, :3].sum() > 0:
                        array = preprocess_digit(canvas.image_data)
            else:
                st.info(
                    "The drawing canvas component is not available on this host, so use "
                    "an upload instead."
                )
        with right:
            upload = st.file_uploader("…or upload a picture of a digit", type=["png", "jpg", "jpeg"])
            if upload is not None:
                array = preprocess_digit(Image.open(upload))

        if array is None:
            st.caption("Draw something or upload an image and the prediction appears here.")
        else:
            show_prediction(state["model"], array)

    with browse_tab:
        st.subheader("Held-out digits the network never trained on")
        st.write(
            f"Accuracy on these {len(state['y_val'])} digits: "
            f"**{state['val_acc'] * 100:.2f}%**."
        )
        index = st.slider("Digit", 0, len(state["y_val"]) - 1, 0)
        sample = state["x_val"][index: index + 1]
        true_label = int(state["y_val"][index])
        probabilities, best, confidence = classify(state["model"], sample)
        left, right = st.columns([1, 2])
        with left:
            st.image(preview(sample), caption=f"True label: {true_label}", width=200)
        with right:
            verdict = "correct" if best == true_label else f"wrong, said {best}"
            st.metric("Prediction", str(best), f"{confidence * 100:.1f}% confident")
            st.caption(f"True label {true_label} — {verdict}")
            st.bar_chart({"probability": probabilities}, x_label="digit", y_label="probability", height=240)

        with st.expander("Confusion matrix on the held-out digits"):
            predictions = state["model"].predict(state["x_val"])
            matrix = confusion_matrix(predictions, state["y_val"], NUM_CLASSES)
            st.dataframe(
                pd.DataFrame(
                    matrix,
                    index=[f"pred {i}" for i in range(NUM_CLASSES)],
                    columns=[f"true {i}" for i in range(NUM_CLASSES)],
                )
            )

        with st.expander("Training curves of the shipped weights"):
            history = state["bundle"]["history"]
            epochs = list(range(1, history.shape[1] + 1))
            st.line_chart(
                pd.DataFrame(
                    {"train accuracy": history[1], "validation accuracy": history[3]},
                    index=epochs,
                ),
                x_label="epoch",
                y_label="accuracy",
                height=240,
            )
            st.line_chart(
                pd.DataFrame(
                    {"train loss": history[0], "validation loss": history[2]},
                    index=epochs,
                ),
                x_label="epoch",
                y_label="loss",
                height=240,
            )
            st.caption(f"{len(epochs)} epochs were recorded for these weights.")

    with train_tab:
        st.subheader("Retrain the network from scratch")
        st.write(
            "This trains a brand-new network with the same architecture, in this "
            "browser session, and shows each epoch as it finishes. It takes a few "
            "seconds per epoch on this host."
        )
        left, right, third = st.columns(3)
        epochs = left.number_input("Epochs", min_value=1, max_value=10, value=3, step=1)
        learning_rate = right.number_input(
            "Learning rate", min_value=0.0001, max_value=0.05, value=0.003, step=0.001, format="%.4f"
        )
        batch_size = third.number_input("Batch size", min_value=8, max_value=256, value=64, step=8)
        training_size = st.slider(
            "Training digits per epoch",
            min_value=200,
            max_value=len(state["y_train"]),
            value=min(800, len(state["y_train"])),
            step=100,
            help="A subset keeps each epoch short enough to watch on a free host.",
        )
        x_train_run = state["x_train"][:training_size]
        y_train_run = state["y_train"][:training_size]
        x_val_run = state["x_val"][:200]
        y_val_run = state["y_val"][:200]

        if st.button("Start training", type="primary"):
            model = build_model(learning_rate=float(learning_rate))
            progress = st.progress(0.0, text="Starting…")
            status = st.empty()
            accuracy_chart = st.empty()
            history = {"train_accuracy": [], "val_accuracy": [], "train_loss": [], "val_loss": []}
            for epoch in range(int(epochs)):
                step = model.train(
                    x_train_run,
                    y_train_run,
                    x_val_run,
                    y_val_run,
                    epochs=1,
                    batch_size=int(batch_size),
                    verbose=False,
                )
                history["train_accuracy"] += step.train_accuracy
                history["val_accuracy"] += step.val_accuracy
                history["train_loss"] += step.train_loss
                history["val_loss"] += step.val_loss
                progress.progress(
                    (epoch + 1) / int(epochs),
                    text=f"Epoch {epoch + 1} of {int(epochs)} — validation accuracy "
                    f"{step.val_accuracy[-1] * 100:.2f}%",
                )
                status.write(
                    f"Epoch {epoch + 1}: train loss {step.train_loss[-1]:.4f}, "
                    f"train accuracy {step.train_accuracy[-1] * 100:.2f}%, "
                    f"validation loss {step.val_loss[-1]:.4f}, "
                    f"validation accuracy {step.val_accuracy[-1] * 100:.2f}%"
                )
                accuracy_chart.line_chart(
                    {
                        "train accuracy": history["train_accuracy"],
                        "validation accuracy": history["val_accuracy"],
                    },
                    x_label="epoch",
                    y_label="accuracy",
                    height=260,
                )
            st.success(
                f"Done. Final validation accuracy {history['val_accuracy'][-1] * 100:.2f}% "
                "on the held-out digits."
            )
            st.caption(
                "The shipped model's held-out accuracy is "
                f"{state['val_acc'] * 100:.2f}%; a few epochs from random init will be lower."
            )


if __name__ == "__main__":
    main()
