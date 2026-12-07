# Cropai — Crop Disease Detection Web App (Class 12 CBSE AI Project)

A Streamlit web application for classifying crop-leaf images using transfer learning (`MobileNetV2`) and TensorFlow Datasets (`plant_village`).

## SDG Alignment

- **SDG 2 (Zero Hunger):** Supports educational awareness around protecting crop health and yields.
- **SDG 12 (Responsible Consumption and Production):** Highlights targeted crop care rather than indiscriminate spraying.

## Important Limitations

- This is a Class 12 CBSE educational prototype, not a substitute for an agronomist or plant pathologist.
- It does **not** predict biological disease severity or stage.
- Accuracy on real-world farm photographs may differ from controlled dataset images.

## Files

- `app.py` — Streamlit web app, image preprocessing, in-memory training/caching, validation check, and prediction log.
- `train_model.py` — Standalone script (`python train_model.py 5`) to train and export `crop_disease_model.keras`, `class_names.json`, and `metrics.json`.
- `requirements.txt` — Python package dependencies.
- `runtime.txt` — Pins Python 3.11 for cloud deployment.
- `.gitignore` — Ignores virtual environments, caches, logs, and local model artifacts.

## GitHub and Streamlit Community Cloud

1. Place `app.py`, `train_model.py`, `requirements.txt`, `runtime.txt`, `.gitignore`, and `README.md` in the root of your GitHub repository.
2. In Streamlit Community Cloud (`https://share.streamlit.io/`), set **Main file path** to `app.py` and Python version to **3.11**.
3. Deploy or reboot the app and test with a crop-leaf image.
