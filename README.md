# Cropai — Crop Disease Detection Web App (Class 12 CBSE AI Project)

A Streamlit web application for classifying crop-leaf images using MobileNetV2 transfer learning.

## SDG Alignment

- **SDG 2 (Zero Hunger):** Supports educational awareness around protecting crop health and yields.
- **SDG 12 (Responsible Consumption and Production):** Highlights targeted crop care rather than excessive chemical spraying.

## Important Limitations

- This is a Class 12 CBSE educational prototype, not a professional agricultural diagnosis tool.
- It does **not** predict biological disease severity or progression stage.

## Files

- `app.py` — Streamlit web application with leaf image upload, MobileNetV2 inference, validation evaluation, and prediction log.
- `train_model.py` — Standalone script (`python train_model.py 6`) to train and save `crop_disease_model.keras`, `class_names.json`, and `metrics.json`.
- `requirements.txt` — Minimal pinned Python dependencies (`streamlit`, `tensorflow`, `numpy`, `Pillow`) for reliable cloud installation.
- `runtime.txt` — Pins Python 3.11 for Streamlit Community Cloud.
