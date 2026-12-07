import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

IMG_SIZE = (160, 160)
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 5
MODEL_PATH = Path("crop_disease_model.keras")
CLASSES_PATH = Path("class_names.json")
METRICS_PATH = Path("metrics.json")


def build_model(num_classes: int) -> tf.keras.Model:
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    print("Loading PlantVillage dataset...")
    full_ds, info = tfds.load(
        "plant_village",
        split="train",
        with_info=True,
        as_supervised=True,
        shuffle_files=False,
    )
    class_names = list(info.features["label"].names)
    total_examples = int(info.splits["train"].num_examples)
    train_size = int(0.8 * total_examples)

    with open(CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    shuffled = full_ds.shuffle(
        buffer_size=min(total_examples, 10000),
        seed=42,
        reshuffle_each_iteration=False,
    )

    def prep(image, label):
        image = tf.image.resize(image, IMG_SIZE, method="bilinear")
        image = tf.cast(image, tf.float32)
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        return image, label

    train_ds = (
        shuffled.take(train_size)
        .map(prep, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(32)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        shuffled.skip(train_size)
        .map(prep, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(32)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_model(len(class_names))
    print(f"Training MobileNetV2 for {EPOCHS} epochs...")
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=1)

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"Validation accuracy: {val_acc * 100:.2f}% | Loss: {val_loss:.4f}")

    model.save(str(MODEL_PATH))
    print(f"Saved model to: {MODEL_PATH.resolve()}")

    y_true, y_pred = [], []
    for imgs, labels in val_ds:
        preds = np.argmax(model.predict(imgs, verbose=0), axis=1)
        y_true.append(labels.numpy())
        y_pred.append(preds)
    y_true_arr = np.concatenate(y_true, axis=0)
    y_pred_arr = np.concatenate(y_pred, axis=0)

    cm = np.zeros((len(class_names), len(class_names)), dtype=int)
    for t, p in zip(y_true_arr, y_pred_arr):
        cm[int(t), int(p)] += 1

    metrics = {
        "validation_accuracy": round(float(val_acc), 4),
        "validation_loss": round(float(val_loss), 4),
        "validation_samples": int(len(y_true_arr)),
        "confusion_matrix": cm.tolist(),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to: {METRICS_PATH.resolve()}")


if __name__ == "__main__":
    main()
