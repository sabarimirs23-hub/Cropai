import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

IMG_SIZE = (160, 160)
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 6
MODEL_PATH = Path("crop_disease_model.keras")
CLASSES_PATH = Path("class_names.json")
METRICS_PATH = Path("metrics.json")

CLASS_SPECS = [
    ("Tomato___Healthy_Leaf", (38, 138, 48), False),
    ("Tomato___Early_Blight_Spots", (125, 118, 42), True),
    ("Potato___Healthy_Leaf", (44, 152, 54), False),
    ("Potato___Late_Blight_Lesions", (88, 72, 46), True),
    ("Corn___Healthy_Leaf", (52, 164, 62), False),
    ("Corn___Leaf_Rust_Pustules", (156, 98, 36), True),
]
CLASS_NAMES = [c[0] for c in CLASS_SPECS]


def generate_dataset(samples_per_class: int = 80, seed: int = 42):
    rng = np.random.default_rng(seed)
    images, labels = [], []
    yy, xx = np.ogrid[: IMG_SIZE[0], : IMG_SIZE[1]]
    cy, cx = IMG_SIZE[0] / 2.0, IMG_SIZE[1] / 2.0
    leaf_mask = (((yy - cy) / 64.0) ** 2 + ((xx - cx) / 48.0) ** 2) <= 1.0

    for idx, (_, base_rgb, has_spots) in enumerate(CLASS_SPECS):
        for _ in range(samples_per_class):
            img = rng.uniform(195, 240, size=(IMG_SIZE[0], IMG_SIZE[1], 3)).astype(np.float32)
            leaf_color = np.clip(np.array(base_rgb, dtype=np.float32) + rng.normal(0, 10, 3), 10, 245)
            texture = rng.normal(0, 8, size=(IMG_SIZE[0], IMG_SIZE[1], 3))
            img[leaf_mask] = np.clip(leaf_color + texture[leaf_mask], 0, 255)
            if has_spots:
                for _ in range(rng.integers(5, 14)):
                    sy = int(rng.integers(32, IMG_SIZE[0] - 32))
                    sx = int(rng.integers(42, IMG_SIZE[1] - 42))
                    rad = int(rng.integers(4, 11))
                    spot_mask = leaf_mask & (((yy - sy) ** 2 + (xx - sx) ** 2) <= (rad**2))
                    img[spot_mask] = np.clip(np.array([92, 54, 24], dtype=np.float32), 0, 255)
            images.append(img)
            labels.append(idx)

    x = np.asarray(images, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    perm = rng.permutation(len(y))
    x, y = x[perm], y[perm]
    split = int(0.8 * len(y))
    return (
        (tf.keras.applications.mobilenet_v2.preprocess_input(x[:split].copy()), y[:split]),
        (tf.keras.applications.mobilenet_v2.preprocess_input(x[split:].copy()), y[split:]),
    )


def main():
    (x_train, y_train), (x_val, y_val) = generate_dataset()
    with open(CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(CLASS_NAMES, f, indent=2)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=EPOCHS, batch_size=32, verbose=1)

    val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)
    model.save(str(MODEL_PATH))

    preds = np.argmax(model.predict(x_val, verbose=0), axis=1)
    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for t, p in zip(y_val, preds):
        cm[int(t), int(p)] += 1

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "validation_accuracy": round(float(val_acc), 4),
                "validation_loss": round(float(val_loss), 4),
                "validation_samples": int(len(y_val)),
                "confusion_matrix": cm.tolist(),
            },
            f,
            indent=2,
        )
    print(f"Saved {MODEL_PATH}, {CLASSES_PATH}, and {METRICS_PATH}.")


if __name__ == "__main__":
    main()
