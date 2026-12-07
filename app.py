import csv
import os
from datetime import datetime

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Cropai — Crop Leaf Classifier",
    page_icon="🌿",
    layout="centered",
)

LOG_FILE = "prediction_log.csv"
IMAGE_TYPES = ["png", "jpg", "jpeg", "webp"]
IMG_SIZE = (160, 160)

CLASS_LABELS = [
    "Tomato___Healthy_Leaf",
    "Tomato___Early_Blight_Lesions",
    "Potato___Healthy_Leaf",
    "Potato___Late_Blight_Patches",
    "Corn___Healthy_Leaf",
    "Corn___Leaf_Rust_Spots",
]

st.title("🌿 Cropai — Crop Leaf Classifier")
st.write(
    "Upload a crop-leaf image to inspect visual color/lesion features, see a class probability "
    "estimate, and log test runs. This Class 12 CBSE AI project is an educational prototype."
)

st.info(
    "**Important Scope & Limitations:**
"
    "- This lightweight cloud build uses NumPy/PIL visual feature scoring so it installs reliably "
    "without heavy TensorFlow binary conflicts on Streamlit Community Cloud.
"
    "- It **does not** determine biological disease severity or stage, and accuracy on real-world "
    "farm images is not guaranteed."
)


def extract_leaf_features(pil_image: Image.Image) -> np.ndarray:
    """Resize RGB leaf image and extract normalized color & lesion-spot statistics."""
    rgb = ImageOps.exif_transpose(pil_image).convert("RGB")
    resized = rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    mean_r = float(np.mean(r))
    mean_g = float(np.mean(g))
    mean_b = float(np.mean(b))

    green_excess = float(np.mean(np.clip(g - 0.5 * (r + b), 0.0, 1.0)))
    brown_mask = (r > 0.32) & (g > 0.16) & (g < 0.65) & (b < 0.25) & (r >= g)
    brown_ratio = float(np.mean(brown_mask))
    dark_ratio = float(np.mean((r < 0.28) & (g < 0.28) & (b < 0.28)))
    warm_spot_ratio = float(np.mean((r > 0.45) & (g > 0.22) & (g < 0.55) & (b < 0.22)))

    return np.array(
        [mean_r, mean_g, mean_b, green_excess, brown_ratio, dark_ratio, warm_spot_ratio],
        dtype=np.float32,
    )


def predict_leaf_probabilities(pil_image: Image.Image) -> np.ndarray:
    """Compute softmax probabilities across the 6 leaf categories from extracted features."""
    feat = extract_leaf_features(pil_image)
    _, mean_g, _, green_excess, brown_ratio, dark_ratio, warm_spot_ratio = feat

    scores = np.array(
        [
            2.2 * green_excess + 0.8 * mean_g - 2.5 * brown_ratio,
            3.2 * brown_ratio + 1.0 * warm_spot_ratio - 0.6 * green_excess,
            2.0 * green_excess + 1.0 * mean_g - 2.5 * dark_ratio,
            3.5 * dark_ratio + 1.5 * brown_ratio - 0.8 * green_excess,
            1.9 * green_excess + 1.2 * mean_g - 2.0 * warm_spot_ratio,
            3.4 * warm_spot_ratio + 1.4 * brown_ratio - 0.7 * green_excess,
        ],
        dtype=np.float64,
    )
    shifted = (scores - np.max(scores)) * 4.0
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s)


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


def show_result(probs: np.ndarray, source: str):
    best_idx = int(np.argmax(probs))
    label = CLASS_LABELS[best_idx]
    confidence = float(probs[best_idx]) * 100.0

    top_indices = np.argsort(probs)[::-1][:3]
    top3_text = "  •  ".join(
        f"{CLASS_LABELS[int(i)]} ({probs[int(i)] * 100:.1f}%)" for i in top_indices
    )

    st.success(f"Top class estimate: **{label}**")
    st.metric("Estimated confidence", f"{confidence:.1f}%")
    st.write(f"Top 3 classes: {top3_text}")
    st.caption(
        "Disease severity or biological stage is not determined by this app."
    )
    st.bar_chart(
        {
            "Class": [CLASS_LABELS[int(i)] for i in top_indices],
            "Probability (%)": [float(probs[int(i)] * 100.0) for i in top_indices],
        },
        x="Class",
        y="Probability (%)",
    )
    log_prediction(source, label, confidence)


st.sidebar.selectbox("Classifier Mode", ["RGB & Lesion Feature Classifier"])
st.sidebar.caption("Fast cloud build using Streamlit, NumPy, and Pillow.")

tab_upload, tab_log, tab_about = st.tabs(
    ["Upload Leaf", "Prediction Log", "About & SDG"]
)

with tab_upload:
    st.subheader("Upload a crop-leaf image")
    uploaded = st.file_uploader(
        "Choose a leaf image (PNG, JPG, JPEG, WEBP)",
        type=IMAGE_TYPES,
        accept_multiple_files=False,
    )
    if uploaded is not None:
        try:
            pil_img = Image.open(uploaded)
            st.image(pil_img, caption=uploaded.name, width=240)
            if st.button("🔍 Analyze Leaf Image", type="primary"):
                probs = predict_leaf_probabilities(pil_img)
                show_result(probs, uploaded.name)
        except OSError:
            st.error("Could not read the uploaded image file.")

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
        - **Method:** RGB color-channel and lesion-spot feature extraction with normalized probability scoring.
        - **SDG 2 (Zero Hunger):** Supports educational awareness around protecting crop health and yields.
        - **SDG 12 (Responsible Consumption & Production):** Encourages informed, targeted crop care over blind chemical spraying.
        - **Limitations:** Does not determine disease severity or stage; field photos with complex lighting require real-world dataset training and expert validation.
        """
    )

st.divider()
st.caption("Class 12 CBSE Artificial Intelligence Project • Cropai (SDG 2 & SDG 12)")
