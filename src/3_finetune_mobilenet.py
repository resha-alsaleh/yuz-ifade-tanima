import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
tf.keras.utils.set_random_seed(SEED)

TRAIN_DIR = os.path.join("data", "train")
TEST_DIR = os.path.join("data", "test")
MODEL_DIR = "models"
BATCH_SIZE = 64
EPOCHS_FT = 10

# 1) Verileri yükle
train_ds_raw = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, labels="inferred", label_mode="categorical",
    color_mode="grayscale", batch_size=BATCH_SIZE, image_size=(48, 48),
    shuffle=True, seed=SEED
)
test_ds_raw = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR, labels="inferred", label_mode="categorical",
    color_mode="grayscale", batch_size=BATCH_SIZE, image_size=(48, 48),
    shuffle=False
)
class_names = train_ds_raw.class_names

val_batches = max(1, int(tf.data.experimental.cardinality(train_ds_raw).numpy() * 0.15))
val_ds_raw = train_ds_raw.take(val_batches)
train_split_raw = train_ds_raw.skip(val_batches)

# 2) Sınıf ağırlıklarını hesapla (disgust vb. azınlık sınıflar için)
y_train_int = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in train_split_raw], axis=0)
weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train_int), y=y_train_int)
class_weights = dict(enumerate(weights))
print("Sınıf ağırlıkları:", {class_names[k]: round(float(v), 2) for k, v in class_weights.items()})

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.08),
])

def prep_mobilenet(ds, training=False):
    def _map(x, y):
        x = tf.image.grayscale_to_rgb(x)
        x = tf.image.resize(x, (96, 96))
        x = preprocess_input(tf.cast(x, tf.float32))
        return x, y
    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

# 3) Kayıtlı MobileNetV2'yi yükle ve son 30 katmanı aç
model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "mobilenet_v2.keras"))
base_model = model.layers[1]
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

ckpt_path = os.path.join(MODEL_DIR, "mobilenet_v2_finetuned.keras")
callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
    ModelCheckpoint(ckpt_path, monitor="val_accuracy", save_best_only=True),
]

# 4) Fine-tuning eğitimi
model.fit(
    prep_mobilenet(train_split_raw, training=True),
    validation_data=prep_mobilenet(val_ds_raw, training=False),
    epochs=EPOCHS_FT,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# 5) Test değerlendirmesi
test_ds = prep_mobilenet(test_ds_raw, training=False)
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds_raw], axis=0)

print("\n=== MobileNetV2 FINE-TUNED SONUÇLARI ===")
print(f"Test Accuracy: {test_acc:.4f} | Test Loss: {test_loss:.4f}")
print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

with open(os.path.join(MODEL_DIR, "mobilenet_finetuned_ozet.json"), "w", encoding="utf-8") as f:
    json.dump({"model": "MobileNetV2_FineTuned", "test_accuracy": float(test_acc), "test_loss": float(test_loss)}, f, indent=2)