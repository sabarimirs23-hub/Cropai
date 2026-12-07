# Crop Disease Detection Web App

## Features
- Upload a crop-leaf image and predict a class learned from the dataset.
- Show model confidence and top three predictions.
- Show validation accuracy, confusion matrix, precision, recall and F1 score.
- Show an experimental visible symptom-area estimate. This is **not** a validated disease-stage prediction.

## 1. Install dependencies
Use Python 3.10 or 3.11, then run:
```bash
python -m pip install -r requirements.txt
```

## 2. Prepare a dataset
Use a legally accessible crop disease dataset such as PlantVillage. Extract it into class subfolders, for example:
```
dataset/
  Tomato___Early_blight/
  Tomato___Late_blight/
  Tomato___healthy/
  Potato___Early_blight/
  Potato___Late_blight/
```
Each folder must contain images. Folder names become model labels.

## 3. Train
```bash
python train_model.py --data_dir dataset --epochs 8
```
The first run downloads MobileNetV2 pretrained weights. Training creates `crop_disease_model.keras`, `class_names.json` and `metrics.json`. Accuracy is calculated from a held-out validation split; it is not a guaranteed value.

## 4. Run the website locally
```bash
streamlit run app.py
```
Open the local URL printed in the terminal, usually `http://localhost:8501`.

## Important limitations
This is an educational prototype, not a professional diagnosis. Model performance depends on dataset quality and may be lower on real farm images. The symptom-area estimate uses a simplistic color heuristic and cannot reliably identify early, middle or late biological disease stages. Confirm important decisions with a qualified agricultural expert.
