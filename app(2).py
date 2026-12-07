import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

MODEL_FILE = Path("crop_disease_model.keras")
CLASS_FILE = Path("class_names.json")
METRICS_FILE = Path("metrics.json")
IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="Cropai - Crop Disease Detection",
    page_icon="🌿",
    layout="wide",
)

st.title("🌿 Cropai — Crop Disease Detection")
st.caption("Class XII Artificial Intelligence project | SDG 2: Zero Hunger")
st.info(
    "Educational prototype only. AI results can be wrong. Confirm crop-health "
    "decisions with a qualified agricultural expert."
)

@st.cache_resource
def load_model_files():
    """Load the trained model only when both required files exist."""
    if not MODEL_FILE.is_file() or not CLASS_FILE.is_file():
        return None, None, None

    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(MODEL_FILE)
        class_names = json.loads(CLASS_FILE.read_text(encoding="utf-8"))
        if not isinstance(class_names, list) or not class_names:
            raise ValueError("class_names.json must contain a non-empty JSON list.")
        return model, class_names, None
    except Exception as exc:
        return None, None, str(exc)


def prepare_image(image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def estimate_visible_symptom_area(image):
    """Rough colour estimate only; not a disease diagnosis or disease stage."""
    arr = np.asarray(image.convert("RGB").resize((160, 160)), dtype=np.int16)
    red, green, blue = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    leaf_pixels = (green > red * 0.85) & (green > blue * 0.85) & (green > 35)

    if int(leaf_pixels.sum()) < 100:
        return None, "Not enough green leaf pixels to estimate visible symptom area."

    affected_pixels = leaf_pixels & (
        (red > green * 0.88) | (blue > green * 0.92) | (green < 65)
    )
    percent = float(affected_pixels.sum() / leaf_pixels.sum() * 100)

    if percent < 10:
        category = "Low visible symptom area"
    elif percent < 30:
        category = "Moderate visible symptom area"
    else:
        category = "High visible symptom area"
    return percent, category


model, class_names, load_error = load_model_files()

tab_predict, tab_evaluation, tab_setup = st.tabs(
    ["🔍 Predict", "📊 Evaluation", "🛠️ Setup / Status"]
)

with tab_predict:
    uploaded_file = st.file_uploader(
        "Upload a clear crop-leaf image",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            left, right = st.columns(2)
            left.image(image, caption="Uploaded leaf image", use_container_width=True)

            if model is None:
                right.warning("The trained disease model is not installed yet.")
                right.write(
                    "The website is running, but it cannot honestly predict a crop "
                    "disease until the model has been trained and its files are added "
                    "to this GitHub repository."
                )
                right.write("Required files:")
                right.code(
                    "crop_disease_model.keras\n"
                    "class_names.json\n"
                    "metrics.json  # required for evaluation results"
                )
                right.info(
                    "Do not use a placeholder prediction or a made-up accuracy value. "
                    "See the Setup / Status tab for the next steps."
                )
            else:
                with st.spinner("Analysing the leaf image..."):
                    probabilities = model.predict(prepare_image(image), verbose=0)[0]

                order = np.argsort(probabilities)[::-1]
                best_index = int(order[0])
                confidence = float(probabilities[best_index])

                right.subheader("Model prediction")
                right.metric("Predicted class", class_names[best_index])
                right.metric("Model confidence", f"{confidence * 100:.2f}%")
                right.progress(min(max(confidence, 0.0), 1.0))

                if confidence < 0.60:
                    right.warning(
                        "Low confidence. Try a clearer photo and seek expert advice."
                    )

                right.write("**Top 3 model classes**")
                for index in order[: min(3, len(order))]:
                    right.write(
                        f"{class_names[int(index)]}: "
                        f"{float(probabilities[index]) * 100:.2f}%"
                    )

                right.divider()
                right.subheader("Experimental visible symptom-area estimate")
                percent, label = estimate_visible_symptom_area(image)
                if percent is None:
                    right.info(label)
                else:
                    right.metric("Estimated visible area", f"{percent:.1f}%")
                    right.write(f"**Rough category:** {label}")
                right.caption(
                    "This colour-based estimate is not the biological stage of a "
                    "disease. Lighting, shadows, background and crop type can affect it."
                )
        except Exception as exc:
            st.error(f"Could not read this image: {exc}")

with tab_evaluation:
    st.subheader("Model evaluation")
    if METRICS_FILE.is_file():
        try:
            import pandas as pd

            metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
            if "accuracy" in metrics:
                st.metric("Validation accuracy", f"{float(metrics['accuracy']) * 100:.2f}%")
            c1, c2 = st.columns(2)
            c1.metric("Validation images", str(metrics.get("samples", "N/A")))
            c2.metric("Number of classes", str(len(metrics.get("class_names", []))))

            matrix = metrics.get("confusion_matrix")
            names = metrics.get("class_names")
            if matrix is not None and names is not None:
                st.write("**Confusion matrix — rows: actual, columns: predicted**")
                st.dataframe(
                    pd.DataFrame(matrix, index=names, columns=names),
                    use_container_width=True,
                )

            report = metrics.get("classification_report")
            if report:
                st.write("**Classification report**")
                st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not read metrics.json: {exc}")
    else:
        st.info(
            "Evaluation results are not available yet. Train the model first; "
            "the training script should create metrics.json from validation data."
        )

    st.caption(
        "Validation scores do not guarantee the same performance on real farm photos."
    )

with tab_setup:
    st.subheader("Project status")
    st.write(f"Model file: {'✅ Found' if MODEL_FILE.is_file() else '❌ Missing'}")
    st.write(f"Class labels: {'✅ Found' if CLASS_FILE.is_file() else '❌ Missing'}")
    st.write(f"Evaluation metrics: {'✅ Found' if METRICS_FILE.is_file() else '❌ Missing'}")

    if load_error:
        st.error(f"The model files were found but could not be loaded: {load_error}")

    if model is None:
        st.warning(
            "No trained model is available. This version replaces the confusing "
            "prediction error with setup guidance, but it does not create a model "
            "or produce real predictions by itself."
        )
        st.markdown(
            """
**Next steps**

1. Add a labelled crop-leaf image dataset to the project, with one subfolder per class.
2. Run the repository's `train_model.py` in a Python environment that supports TensorFlow.
3. Confirm that training creates `crop_disease_model.keras`, `class_names.json`, and `metrics.json`.
4. Add the generated files to the repository (or configure persistent model storage), then let Streamlit redeploy.

**Important:** Streamlit Community Cloud deployments may not be a practical place to train a large model. Training on a separate computer or notebook environment may be easier. Since you currently have only a tablet, you can edit files in GitHub's browser interface, but training may require a cloud notebook.
"""
        )
    else:
        st.success("The trained model and class labels loaded successfully.")

with st.expander("About this project"):
    st.markdown(
        """
- Upload a leaf image to classify it among the classes used during training.
- Confidence is the model's probability score, not a guarantee of correctness.
- The symptom-area estimate is experimental and does not identify a biological disease stage.
- Accuracy, confusion matrix, precision, recall and F1-score must come from actual validation results.
- This is a school project, not a substitute for agricultural diagnosis.
"""
    )
