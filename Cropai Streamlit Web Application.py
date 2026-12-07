import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Cropai — Crop Disease Detection",
    page_icon="🌿",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "crop_disease_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
METRICS_PATH = BASE_DIR / "metrics.json"

DEFAULT_IMG_SIZE = (224, 224)


def parse_crop_and_condition(label: str) -> tuple[str, str]:
    """Split standard labels like 'Tomato___Early_blight' into crop and condition."""
    if "___" in label:
        crop_raw, cond_raw = label.split("___", 1)
    else:
        crop_raw, cond_raw = "Unknown Crop", label
    crop = crop_raw.replace("_", " ").strip()
    condition = cond_raw.replace("_", " ").strip()
    return crop, condition


@st.cache_resource(show_spinner="Loading trained model...")
def load_trained_model(model_file: str):
    """Load the Keras model from disk."""
    return tf.keras.models.load_model(model_file)


@st.cache_data(show_spinner="Loading class labels...")
def load_class_names(classes_file: str) -> list[str]:
    """Load ordered class labels from JSON."""
    with open(classes_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise ValueError("class_names.json must be a JSON list of strings.")
    return data


@st.cache_data(show_spinner="Loading evaluation metrics...")
def load_metrics(metrics_file: str) -> dict | None:
    """Load evaluation metrics JSON if present."""
    path = Path(metrics_file)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("metrics.json must contain a JSON object.")
    return data


def prepare_leaf_image(pil_img: Image.Image, target_size: tuple[int, int]) -> np.ndarray:
    """Apply EXIF orientation fix, resize to target_size RGB, and preprocess for MobileNetV2."""
    rgb_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    resized = rgb_img.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


st.title("🌿 Cropai — Crop Disease Detection Web App")
st.caption(
    "Class 12 CBSE AI Project • Educational prototype using transfer learning on leaf imagery"
)

st.info(
    "**Important Scope & Limitation Notice:**\n"
    "- **Disease Severity / Stage:** This classifier predicts crop and disease/health categories only. "
    "Disease severity or biological stage (early, mid, or late) is **not** determined or validated by this model.\n"
    "- **Real-World Farm Images:** Models trained on controlled-condition datasets (such as PlantVillage) "
    "may perform differently on field images with varying sunlight, shadows, soil, or multiple leaf spots."
)

missing_files = [
    name
    for name, p in [
        ("crop_disease_model.keras", MODEL_PATH),
        ("class_names.json", CLASS_NAMES_PATH),
    ]
    if not p.exists()
]

if missing_files:
    st.error(
        "Trained model files are missing from the application directory: "
        + ", ".join(f"`{m}`" for m in missing_files)
    )
    st.markdown(
        "To fix this:\n"
        "1. Run the training notebook in Google Colab to generate `crop_disease_model.keras`, "
        "`class_names.json`, and `metrics.json`.\n"
        "2. Download all three files to your tablet and upload them to the root of your GitHub repository.\n"
        "3. Redeploy or reboot the app on Streamlit Community Cloud."
    )
    st.stop()

try:
    model = load_trained_model(str(MODEL_PATH))
    class_names = load_class_names(str(CLASS_NAMES_PATH))
except Exception as exc:
    st.error(f"Could not load model or class labels: {exc}")
    st.stop()

input_shape = model.input_shape
if isinstance(input_shape, list):
    input_shape = input_shape[0]

if input_shape and len(input_shape) == 4 and input_shape[1] and input_shape[2]:
    img_size = (int(input_shape[1]), int(input_shape[2]))
else:
    img_size = DEFAULT_IMG_SIZE

output_units = model.output_shape[-1] if model.output_shape else None
if output_units is not None and int(output_units) != len(class_names):
    st.error(
        f"Model output classes ({output_units}) do not match `class_names.json` length ({len(class_names)}). "
        "Please regenerate both files together from the same training run."
    )
    st.stop()

metrics_data = None
metrics_error = None
if METRICS_PATH.exists():
    try:
        metrics_data = load_metrics(str(METRICS_PATH))
    except Exception as exc:
        metrics_error = str(exc)

tab_predict, tab_eval, tab_sdg = st.tabs(
    ["Leaf Prediction", "Model Evaluation", "SDG Alignment"]
)

with tab_predict:
    st.subheader("Upload a Crop-Leaf Image")
    uploaded_file = st.file_uploader(
        "Choose a leaf image (JPG, JPEG, or PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        try:
            pil_image = Image.open(uploaded_file)
            st.image(
                ImageOps.exif_transpose(pil_image).convert("RGB"),
                caption=f"Uploaded image: {uploaded_file.name}",
                use_container_width=True,
            )

            if st.button("Analyze Leaf Image", type="primary"):
                with st.spinner("Running model inference..."):
                    batch = prepare_leaf_image(pil_image, img_size)
                    raw_preds = model.predict(batch, verbose=0)[0]
                    probs = np.asarray(raw_preds, dtype=np.float64)

                    prob_sum = float(np.sum(probs))
                    if prob_sum <= 0 or not np.isclose(prob_sum, 1.0, atol=1e-2):
                        exp_p = np.exp(probs - np.max(probs))
                        probs = exp_p / np.sum(exp_p)

                    top_k = min(3, len(class_names))
                    top_indices = np.argsort(probs)[::-1][:top_k]

                    best_idx = int(top_indices[0])
                    best_label = class_names[best_idx]
                    best_conf = float(probs[best_idx])
                    crop_name, condition_name = parse_crop_and_condition(best_label)

                st.success("Prediction complete.")
                c1, c2, c3 = st.columns(3)
                c1.metric("Predicted Crop", crop_name)
                c2.metric("Predicted Condition", condition_name)
                c3.metric("Confidence Score", f"{best_conf * 100:.2f}%")

                st.markdown(f"**Raw Class Label:** `{best_label}`")
                st.caption(
                    "Disease severity or progression stage is not determined by this classifier."
                )

                st.markdown("#### Top Predictions")
                top_rows = [
                    {
                        "Rank": rank + 1,
                        "Class Label": class_names[int(idx)],
                        "Confidence (%)": round(float(probs[int(idx)]) * 100, 2),
                    }
                    for rank, idx in enumerate(top_indices)
                ]
                st.dataframe(top_rows, use_container_width=True, hide_index=True)

        except Exception as exc:
            st.error(f"Failed to process uploaded image: {exc}")

with tab_eval:
    st.subheader("Held-Out Validation Evaluation")
    if metrics_error:
        st.warning(f"`metrics.json` could not be parsed: {metrics_error}")
    elif metrics_data is None:
        st.info(
            "`metrics.json` is not present yet. Add `metrics.json` to the repository root "
            "to display held-out validation accuracy, loss, per-class scores, and confusion matrix."
        )
    else:
        m1, m2, m3, m4 = st.columns(4)
        val_acc = metrics_data.get("validation_accuracy")
        val_loss = metrics_data.get("validation_loss")
        val_samples = metrics_data.get("validation_samples")
        macro_f1 = metrics_data.get("macro_f1_score")

        m1.metric(
            "Validation Accuracy",
            f"{float(val_acc) * 100:.2f}%" if val_acc is not None else "N/A",
        )
        m2.metric(
            "Validation Loss",
            f"{float(val_loss):.4f}" if val_loss is not None else "N/A",
        )
        m3.metric(
            "Macro F1 Score",
            f"{float(macro_f1):.4f}" if macro_f1 is not None else "N/A",
        )
        m4.metric(
            "Validation Samples",
            f"{int(val_samples):,}" if val_samples is not None else "N/A",
        )

        per_class = metrics_data.get("per_class")
        if isinstance(per_class, list) and len(per_class) > 0:
            st.markdown("#### Per-Class Metrics")
            st.dataframe(per_class, use_container_width=True, hide_index=True)

        cm = metrics_data.get("confusion_matrix")
        if isinstance(cm, list) and len(cm) > 0:
            st.markdown("#### Confusion Matrix (Rows = True Label, Columns = Predicted Label)")
            cm_arr = np.asarray(cm, dtype=int)
            st.dataframe(cm_arr, use_container_width=True)

with tab_sdg:
    st.subheader("Alignment with UN Sustainable Development Goals (SDGs)")
    st.markdown(
        "- **SDG 2 (Zero Hunger):** Early awareness of crop diseases helps protect staple yields and "
        "supports smallholder farming knowledge alongside qualified agricultural guidance.\n"
        "- **SDG 12 (Responsible Consumption and Production):** Identifying specific plant conditions "
        "encourages targeted, responsible agricultural inputs rather than blind or excessive spraying, "
        "reducing chemical waste and crop loss."
    )