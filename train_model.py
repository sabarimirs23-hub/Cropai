import argparse, json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

SIZE=(224,224)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data_dir", default="dataset")
    p.add_argument("--epochs", type=int, default=8)
    args=p.parse_args()
    root=Path(args.data_dir)
    if not root.is_dir():
        raise SystemExit(f"Dataset folder not found: {root.resolve()}")
    train=tf.keras.utils.image_dataset_from_directory(root, validation_split=.2, subset="training", seed=42, image_size=SIZE, batch_size=32)
    val=tf.keras.utils.image_dataset_from_directory(root, validation_split=.2, subset="validation", seed=42, image_size=SIZE, batch_size=32, shuffle=False)
    classes=train.class_names
    if len(classes)<2: raise SystemExit("Dataset needs at least two class subfolders.")
    auto=tf.data.AUTOTUNE
    train=train.cache().shuffle(1000).prefetch(auto)
    val=val.cache().prefetch(auto)
    aug=tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal"),tf.keras.layers.RandomRotation(.08),tf.keras.layers.RandomZoom(.08)])
    base=tf.keras.applications.MobileNetV2(input_shape=(224,224,3),include_top=False,weights="imagenet")
    base.trainable=False
    inputs=tf.keras.Input((224,224,3))
    x=aug(inputs)
    x=tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x=base(x,training=False)
    x=tf.keras.layers.GlobalAveragePooling2D()(x)
    x=tf.keras.layers.Dropout(.25)(x)
    outputs=tf.keras.layers.Dense(len(classes),activation="softmax")(x)
    model=tf.keras.Model(inputs,outputs)
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    print("Classes:",classes)
    model.fit(train,validation_data=val,epochs=args.epochs)
    loss,acc=model.evaluate(val,verbose=0)
    yt,yp=[],[]
    for x,y in val:
        yt.extend(y.numpy().tolist())
        yp.extend(np.argmax(model.predict(x,verbose=0),axis=1).tolist())
    cm=confusion_matrix(yt,yp,labels=list(range(len(classes))))
    report=classification_report(yt,yp,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0)
    model.save("crop_disease_model.keras")
    Path("class_names.json").write_text(json.dumps(classes,indent=2))
    metrics={"accuracy":float(accuracy_score(yt,yp)),"loss":float(loss),"samples":len(yt),"class_names":classes,"confusion_matrix":cm.tolist(),"classification_report":report}
    Path("metrics.json").write_text(json.dumps(metrics,indent=2))
    print(f"Validation accuracy: {acc*100:.2f}%")
    print("Saved crop_disease_model.keras, class_names.json and metrics.json")
if __name__=="__main__": main()
