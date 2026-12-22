import os
import time
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

# Tekrarlanabilirlik ve klasörler
SEED = 42
tf.keras.utils.set_random_seed(SEED)

TRAIN_DIR = os.path.join("data", "train")
TEST_DIR = os.path.join("data", "test")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS_CNN = 25
EPOCHS_MOBILENET = 15

# 1) Veri setlerini yükle (48x48 gri tonlama)
train_ds_raw = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="categorical",
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=True,
    seed=SEED,
)

test_ds_raw = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="categorical",
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=False,
)

class_names = train_ds_raw.class_names
num_classes = len(class_names)
print("Sınıflar:", class_names)

# Eğitim setinin %15'ini doğrulama (validation) için ayır
val_batches = max(1, int(tf.data.experimental.cardinality(train_ds_raw).numpy() * 0.15))
val_ds_raw = train_ds_raw.take(val_batches)
train_split_raw = train_ds_raw.skip(val_batches)

# Veri artırma (Simple CNN için)
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.08),
])

AUTOTUNE = tf.data.AUTOTUNE


def prep_simple_cnn(ds, training=False):
    def _map(x, y):
        x = tf.cast(x, tf.float32) / 255.0
        return x, y
    ds = ds.map(_map, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def prep_mobilenet(ds, training=False):
    def _map(x, y):
        # 48x48 grayscale -> 96x96 RGB (MobileNetV2 gereksinimi)
        x = tf.image.grayscale_to_rgb(x)
        x = tf.image.resize(x, (96, 96))
        x = preprocess_input(tf.cast(x, tf.float32))
        return x, y
    ds = ds.map(_map, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def build_simple_cnn(input_shape=(48, 48, 1), classes=7):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="SimpleCNN")


def build_mobilenet_v2(input_shape=(96, 96, 3), classes=7):
    base = MobileNetV2(include_top=False, weights="imagenet", input_shape=input_shape)
    base.trainable = False  # Önce özellik çıkarıcıyı dondur

    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="MobileNetV2")


def plot_history_and_cm(history, y_true, y_pred, name):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Accuracy
    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Val")
    axes[0].set_title(f"{name} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    # Loss
    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Val")
    axes[1].set_title(f"{name} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_title(f"{name} - Confusion Matrix")
    axes[2].set_xticks(range(num_classes))
    axes[2].set_yticks(range(num_classes))
    axes[2].set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    axes[2].set_yticklabels(class_names, fontsize=8)
    plt.colorbar(im, ax=axes[2], fraction=0.046)

    plt.tight_layout()
    out_path = os.path.join(MODEL_DIR, f"{name.lower()}_sonuclar.png")
    plt.savefig(out_path, dpi=180)
    plt.close()


def evaluate_model(model, test_ds, name, train_time):
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    y_prob = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds_raw], axis=0)

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    print(f"\n=== {name} TEST SONUÇLARI ===")
    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Eğitim Süresi : {train_time:.1f} sn")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    return {
        "model": name,
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "train_time_sec": float(train_time),
        "params": int(model.count_params()),
        "y_true": y_true,
        "y_pred": y_pred,
    }


results = []

# --- MODEL 1: Simple CNN ---
cnn = build_simple_cnn(classes=num_classes)
cnn.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
cnn_ckpt = os.path.join(MODEL_DIR, "simple_cnn.keras")
callbacks_cnn = [
    EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ModelCheckpoint(cnn_ckpt, monitor="val_accuracy", save_best_only=True),
]
t0 = time.time()
hist_cnn = cnn.fit(
    prep_simple_cnn(train_split_raw, training=True),
    validation_data=prep_simple_cnn(val_ds_raw, training=False),
    epochs=EPOCHS_CNN,
    callbacks=callbacks_cnn,
    verbose=1,
)
res_cnn = evaluate_model(cnn, prep_simple_cnn(test_ds_raw, training=False), "SimpleCNN", time.time() - t0)
plot_history_and_cm(hist_cnn, res_cnn["y_true"], res_cnn["y_pred"], "SimpleCNN")
results.append({k: v for k, v in res_cnn.items() if k not in ("y_true", "y_pred")})

# --- MODEL 2: MobileNetV2 ---
mnet = build_mobilenet_v2(classes=num_classes)
mnet.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
mnet_ckpt = os.path.join(MODEL_DIR, "mobilenet_v2.keras")
callbacks_mnet = [
    EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ModelCheckpoint(mnet_ckpt, monitor="val_accuracy", save_best_only=True),
]
t0 = time.time()
hist_mnet = mnet.fit(
    prep_mobilenet(train_split_raw, training=True),
    validation_data=prep_mobilenet(val_ds_raw, training=False),
    epochs=EPOCHS_MOBILENET,
    callbacks=callbacks_mnet,
    verbose=1,
)
res_mnet = evaluate_model(mnet, prep_mobilenet(test_ds_raw, training=False), "MobileNetV2", time.time() - t0)
plot_history_and_cm(hist_mnet, res_mnet["y_true"], res_mnet["y_pred"], "MobileNetV2")
results.append({k: v for k, v in res_mnet.items() if k not in ("y_true", "y_pred")})

# Karşılaştırma özetini JSON olarak kaydet
summary_path = os.path.join(MODEL_DIR, "karsilastirma_ozeti.json")
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("\nKarşılaştırma özeti kaydedildi:", summary_path)