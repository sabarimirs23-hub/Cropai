
CROPCARE - CROP DISEASE PREDICTION WEBSITE
==========================================

IMPORTANT
This is a real upload-and-predict website, but it requires your trained TensorFlow/Keras model.
A website cannot genuinely identify diseases until the model and its exact class-label order are supplied.

FILES
- app.py                 Flask website and prediction backend
- train_model.py         Trains a CNN and creates model.keras + class_names.json
- templates/index.html   Website page
- static/style.css       Responsive design
- model.keras            YOU must copy your trained model here
- class_names.json       YOU must replace the example labels with exact training class names

SETUP (Windows)
1. Install Python 3.10 or 3.11.
2. Extract this ZIP into a folder.
3. Open Command Prompt in that folder.
4. Run:
   py -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
5. Copy your trained Keras model into this folder and name it model.keras.
6. Replace class_names.json with the exact labels in the same order used during model training.
   Example format:
   ["Apple___Apple_scab", "Apple___Black_rot", "Apple___healthy"]
   Do not use the example labels supplied in this starter file.
7. In app.py, set IMG_SIZE to the exact image size used for training (for example 128x128 or 224x224).
8. Run:
   python app.py
9. Open the local address shown in the terminal, usually http://127.0.0.1:5000

MODEL REQUIREMENTS
- The model must accept a batch of RGB images.
- This starter code scales pixel values to 0-1. If your training pipeline used a different preprocessing method, update predict_image() to match it.
- The labels must exactly match the model output order.
- The output layer should return one score/probability per class.

PROJECT FEATURES
- Upload JPG, JPEG, PNG or WEBP leaf images (up to 8 MB)
- Image preview
- Predicted class and confidence percentage
- Top 3 predictions
- Basic next-step guidance
- Low-confidence warning below 60%
- Prediction history saved to predictions.csv
- Responsive layout for mobile and desktop

SAFETY / ACCURACY
This is an educational prototype, not a certified agricultural diagnostic tool.
PlantVillage-style images often have plain backgrounds; real field photographs may produce less reliable predictions.
Do not apply pesticides based only on the result. Confirm uncertain cases with an agriculture expert.

If you do not yet have model.keras, train your CNN first using the PlantVillage dataset, then save it:
    model.save("model.keras")
Also save class labels in the exact order used by the training generator.


HOW TO TRAIN YOUR FIRST MODEL (YOU SAID YOU DO NOT HAVE ONE)
------------------------------------------------------------
1. Download the PlantVillage leaf image dataset from a trusted educational dataset source.
2. Extract it into a folder named "dataset" beside app.py and train_model.py.
3. Inside dataset, keep one folder for each class, with that class's images inside.
   Example:
       dataset/
           Apple___Apple_scab/
           Apple___Black_rot/
           Apple___healthy/
           Tomato___Early_blight/
           Tomato___healthy/
4. Make sure the folders contain image files and not another extra nested folder.
5. Install requirements:
       pip install -r requirements.txt
6. Train:
       python train_model.py
7. Wait for training to finish. It will create model.keras and class_names.json.
8. Start the website:
       python app.py

NOTE: Training may take a while and works best on a computer with sufficient RAM.
The starter model is a school-project prototype. Its accuracy must be measured on
separate unseen test images before making claims about performance. The validation
accuracy printed during training is not a guarantee of accuracy on real farm photos.
