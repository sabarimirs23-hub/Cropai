import csv
import os
from datetime import datetime

import numpy as np
import streamlit as st
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Cropai — Crop Leaf Classifier",
    page_icon="🌿",
    layout="centered",
)

LOG_FILE = "prediction_log.csv"
IMAGE_TYPES = ["png", "jpg", "jpeg", "webp"]
IMG_SIZE = (160, 160)
MAX_TRAIN_SAMPLES = 2400

st.title("🌿 Cropai — Crop Leaf Classifier")
st.write(
    "Upload a crop-leaf image to predict its class and confidence score. "
    "This Class 12 CBSE AI project demonstrates supervised image classification."
)

st.info(
    "**Scope & Limitations:** This classifier predicts leaf categories learned during training. "
    "It **does not** determine biological disease severity or progression stage, and accuracy on "
    "real-world farm photos may differ from controlled dataset images."
)


@st.cache_resource(show_spinner=False)
def get_trained_model():
    """Load dataset, split without overlap, and train a compact MobileNetV2 head in memory."""
    full_ds, info = tfds.load(
        "plant_village",
        split="train",
        with_info=True,
        as_supervised=True,
        shuffle_files=False,
    )
    class_names = list(info.features["label"].names)
    total_count = int(info.splits["train"].num_examples)
    capped_total = min(total_count, MAX_TRAIN_SAMPLES)
    train_count = int(0.8 * capped_total)
    val_count = capped_total - train_count

    shuffled = full_ds.take(capped_total).shuffle(
        buffer_size=capped_total, seed=42, reshuffle_each_iteration=False
    )

    def prep(image, label):
        image = tf.image.resize(image, IMG_SIZE, method="bilinear")
        image = tf.cast(image, tf.float32)
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        return image, label

    train_ds = (
        shuffled.take(train_count)
        .map(prep, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(32)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        shuffled.skip(train_count)
        .take(val_count)
        .map(prep, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(32)
        .prefetch(tf.data.AUTOTUNE)
    )

    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_ds, validation_data=val_ds, epochs=3, verbose=0)
    return model, class_names, val_ds


def preprocess_leaf(pil_image: Image.Image) -> np.ndarray:
    """Resize RGB leaf image and apply MobileNetV2 preprocessing."""
    rgb = ImageOps.exif_transpose(pil_image).convert("RGB")
    resized = rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype="float32")
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


def log_prediction(source: str, label: str, confidence: float):
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", "source", "prediction", "confidence_pct"])
        writer.writerow(
            [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), source, label, f"{confidence:.2f}"]
        )


def read_log():
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def show_result(probs: np.ndarray, class_names: list[str], source: str):
    probs = np.asarray(probs, dtype="float64")
    best_idx = int(np.argmax(probs))
    label = class_names[best_idx]
    confidence = float(probs[best_idx]) * 100.0

    top_indices = np.argsort(probs)[::-1][:3]
    top3_text = "  •  ".join(
        f"{class_names[int(i)]} ({probs[int(i)] * 100:.1f}%)" for i in top_indices
    )

    st.success(f"Predicted class: **{label}**")
    st.metric("Model confidence", f"{confidence:.1f}%")
    st.write(f"Top 3 classes: {top3_text}")
    st.caption(
        "Confidence reflects model output probability on the training distribution; "
        "it does not guarantee real-world accuracy or disease stage."
    )
    st.bar_chart(
        {
            "Class": [class_names[int(i)] for i in top_indices],
            "Probability (%)": [float(probs[int(i)] * 100.0) for i in top_indices],
        },
        x="Class",
        y="Probability (%)",
    )
    log_prediction(source, label, confidence)


@st.cache_data(show_spinner="Evaluating on held-out validation split...")
def evaluate_validation(_model, _val_ds, num_classes: int):
    y_true, y_pred = [], []
    for imgs, labels in _val_ds:
        preds = np.argmax(_model.predict(imgs, verbose=0), axis=1)
        y_true.append(labels.numpy())
        y_pred.append(preds)
    y_true_arr = np.concatenate(y_true, axis=0)
    y_pred_arr = np.concatenate(y_pred, axis=0)

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true_arr, y_pred_arr):
        cm[int(t), int(p)] += 1

    acc = float(np.trace(cm) / max(1, np.sum(cm)))
    return acc, int(len(y_true_arr)), cm


with st.spinner("Preparing Cropai model (cached after first load)..."):
    model, class_names, val_ds = get_trained_model()

st.sidebar.selectbox("Model", ["MobileNetV2 Transfer Learning"])
st.sidebar.caption("Trained on PlantVillage subset in memory; cached across sessions.")

tab_upload, tab_eval, tab_log, tab_about = st.tabs(
    ["Upload Leaf", "Evaluation", "Prediction Log", "About & SDG"]
)

with tab_upload:
    st.subheader("Upload a crop-leaf image")
    uploaded = st.file_uploader(
        "Choose a leaf image",
        type=IMAGE_TYPES,
        accept_multiple_files=False,
    )
    if uploaded is not None:
        try:
            pil_img = Image.open(uploaded)
            st.image(pil_img, caption=uploaded.name, width=240)
            if st.button("🔍 Predict Leaf Class", type="primary"):
                batch = preprocess_leaf(pil_img)
                probs = model.predict(batch, verbose=0)[0]
                show_result(probs, class_names, uploaded.name)
        except OSError:
            st.error("Could not read the uploaded image file.")

with tab_eval:
    st.subheader("Held-out validation evaluation")
    if st.button("📊 Evaluate validation split"):
        st.session_state.show_cropai_eval = True
    if st.session_state.get("show_cropai_eval"):
        acc, n_samples, cm = evaluate_validation(model, val_ds, len(class_names))
        st.metric("Validation accuracy", f"{acc * 100:.2f}%")
        st.write(f"Held-out validation samples evaluated: **{n_samples}**")
        st.write("**Confusion matrix** (rows = true class index, columns = predicted index)")
        st.dataframe(cm)

with tab_log:
    st.subheader("Prediction log")
    rows = read_log()
    if not rows:
        st.info("No predictions logged yet.")
    else:
        st.write(f"Total logged predictions: **{len(rows)}**")
        st.dataframe(rows[-10:][::-1], hide_index=True)
        if st.button("Clear log"):
            os.remove(LOG_FILE)
            st.rerun()

with tab_about:
    st.markdown(
        """
        - **AI method:** Transfer learning with MobileNetV2 (`160x160` RGB) and a dense softmax classifier.
        - **Dataset:** PlantVillage leaf images via TensorFlow Datasets.
        - **SDG 2 (Zero Hunger):** Supports learning around crop health and yield protection.
        - **SDG 12 (Responsible Consumption & Production):** Encourages informed, targeted crop care over blind chemical use.
        - **Limitations:** Does not measure disease severity/stage; real-world field photos may vary in accuracy.
        """
    )

st.divider()
st.caption(
    "Class 12 CBSE Artificial Intelligence Project • Cropai (SDG 2 & SDG 12)"
)
