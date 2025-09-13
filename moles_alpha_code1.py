import argparse
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image as kimage

def build_model(img_size: int = 224):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False
    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model

data_augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
])

def make_datasets(train_dir, val_dir, img_size=224, batch=16):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="binary",
        image_size=(img_size, img_size),
        batch_size=batch,
        shuffle=True
    ).map(lambda x, y: (data_augment(x), y)).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="binary",
        image_size=(img_size, img_size),
        batch_size=batch,
        shuffle=False
    ).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds

def train(train_dir, val_dir, epochs=3, img_size=224, batch=16, out_path="saved_model/moles_alpha.keras"):
    train_ds, val_ds = make_datasets(train_dir, val_dir, img_size, batch)
    model = build_model(img_size)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(out_path, monitor="val_auc", mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=3, restore_best_weights=True)
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    try:
        import matplotlib.pyplot as plt
        os.makedirs("saved_model", exist_ok=True)
        plt.figure()
        plt.plot(history.history.get("accuracy", []), label="train_acc")
        plt.plot(history.history.get("val_accuracy", []), label="val_acc")
        plt.legend(); plt.title("Accuracy"); plt.xlabel("epoch"); plt.ylabel("acc")
        plt.savefig("saved_model/acc_curve.png")
        plt.figure()
        plt.plot(history.history.get("auc", []), label="train_auc")
        plt.plot(history.history.get("val_auc", []), label="val_auc")
        plt.legend(); plt.title("AUC"); plt.xlabel("epoch"); plt.ylabel("auc")
        plt.savefig("saved_model/auc_curve.png")
    except Exception as e:
        print("Plot save error:", e)

def load_model_or_fail(path="saved_model/moles_alpha.keras", img_size=224):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    model = tf.keras.models.load_model(path)
    return model

def predict_one(img_path, model_path="saved_model/moles_alpha.keras", img_size=224, threshold=0.5):
    model = load_model_or_fail(model_path, img_size=img_size)
    img = kimage.load_img(img_path, target_size=(img_size, img_size))
    x = kimage.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    prob = float(model.predict(x, verbose=0)[0][0])
    label = "suspicious" if prob >= threshold else "benign"
    print(f"Prediction: {label} (p={prob:.3f}, threshold={threshold})")
    return label, prob

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_dir", type=str)
    p.add_argument("--val_dir", type=str)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--model_out", type=str, default="saved_model/moles_alpha.keras")
    p.add_argument("--predict", type=str)
    p.add_argument("--model_in", type=str, default="saved_model/moles_alpha.keras")
    p.add_argument("--threshold", type=float, default=0.5)
    return p.parse_args()

def main():
    args = parse_args()
    if args.predict:
        predict_one(args.predict, model_path=args.model_in, img_size=args.img_size, threshold=args.threshold)
        return
    if not args.train_dir or not args.val_dir:
        print("Specify --train_dir and --val_dir for training or --predict for inference.")
        return
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    train(args.train_dir, args.val_dir, args.epochs, args.img_size, args.batch, out_path=args.model_out)

if __name__ == "__main__":
    main()
