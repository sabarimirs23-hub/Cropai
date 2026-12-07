import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL = Path("crop_disease_model.keras")
CLASSES = Path("class_names.json")
METRICS = Path("metrics.json")
SIZE = (224, 224)

st.set_page_config(page_title="Crop Disease AI", page_icon="🌿", layout="wide")
st.title("🌿 Crop Disease Detection")
st.caption("Class XII Artificial Intelligence project")
st.warning("Educational prototype only. Predictions may be wrong; confirm important crop-health decisions with an agricultural expert.")

@st.cache_resource
def get_model():
    if MODEL.exists() and CLASSES.exists():
        return tf.keras.models.load_model(MODEL), json.loads(CLASSES.read_text())
    return None, None

def prepare(im):
    return np.asarray(im.convert("RGB").resize(SIZE), dtype=np.float32)[None, ...] / 255.0

def symptom_estimate(im):
    # Experimental color heuristic, NOT a validated disease-stage classifier.
    a = np.asarray(im.convert("RGB").resize((160, 160)), dtype=np.int16)
    r, g, b = a[:,:,0], a[:,:,1], a[:,:,2]
    leaf = (g > r * .85) & (g > b * .85) & (g > 35)
    if leaf.sum() < 100:
        return None, "Could not estimate symptom area: not enough green leaf pixels detected."
    affected = leaf & ((r > g * .88) | (b > g * .92) | (g < 65))
    pct = float(affected.sum() / leaf.sum() * 100)
    level = "Low visible symptom area" if pct < 10 else ("Moderate visible symptom area" if pct < 30 else "High visible symptom area")
    return pct, level

model, names = get_model()
tabs = st.tabs(["🔍 Predict", "📊 Evaluation", "ℹ️ About"])
with tabs[0]:
    uploaded = st.file_uploader("Upload a clear crop-leaf photo", type=["jpg","jpeg","png","webp"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        left, right = st.columns(2)
        left.image(image, caption="Uploaded image", use_container_width=True)
        if model is None:
            right.error("Model files are missing. Follow README.md to train the model first.")
        else:
            with st.spinner("Analysing leaf..."):
                probs = model.predict(prepare(image), verbose=0)[0]
            order = np.argsort(probs)[::-1]
            idx = int(order[0])
            right.subheader("Prediction")
            right.metric("Predicted crop/disease class", names[idx])
            right.metric("Model confidence", f"{float(probs[idx])*100:.2f}%")
            right.progress(float(probs[idx]))
            if probs[idx] < .60:
                right.warning("Low confidence. Try a clearer photo and do not rely on this prediction alone.")
            right.write("**Top 3 classes**")
            for j in order[:3]:
                right.write(f"{names[int(j)]}: {probs[j]*100:.2f}%")
            right.divider()
            right.subheader("Experimental visible symptom-area estimate")
            pct, label = symptom_estimate(image)
            if pct is None:
                right.info(label)
            else:
                right.metric("Estimated visibly affected area", f"{pct:.1f}%")
                right.write(f"**Rough category:** {label}")
                right.caption("This is not the biological stage of a disease. Color, lighting, background and crop type can make this estimate inaccurate.")

with tabs[1]:
    st.subheader("Model evaluation")
    if METRICS.exists():
        import pandas as pd
        m = json.loads(METRICS.read_text())
        c1,c2,c3 = st.columns(3)
        c1.metric("Validation accuracy", f"{m['accuracy']*100:.2f}%")
        c2.metric("Validation images", str(m["samples"]))
        c3.metric("Number of classes", str(len(m["class_names"])))
        st.write("**Confusion matrix — rows: actual, columns: predicted**")
        st.dataframe(pd.DataFrame(m["confusion_matrix"], index=m["class_names"], columns=m["class_names"]), use_container_width=True)
        st.write("**Classification report**")
        st.dataframe(pd.DataFrame(m["classification_report"]).transpose(), use_container_width=True)
    else:
        st.info("No metrics yet. Train the model with train_model.py; accuracy and confusion matrix will be generated from validation data.")
    st.caption("Validation performance may be higher than performance on real farm photos.")

with tabs[2]:
    st.markdown("""
### How it works
1. User uploads a leaf image.
2. The image is resized to 224 × 224 pixels.
3. A CNN transfer-learning model predicts a class from its training labels.
4. The app displays confidence and the top three classes.
5. A separate color heuristic estimates visible symptom area; it does not diagnose the true disease stage.
6. The evaluation tab shows validation accuracy, a confusion matrix, precision, recall and F1 score.

**Limitations:** only classes in the training dataset can be predicted. This is not a substitute for expert diagnosis or treatment advice.
""")
