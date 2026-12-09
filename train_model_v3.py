
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# Настройки
DATA_FILE = "data/processed/sequences_v3_train.npz"

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MODEL_FILE = MODEL_DIR / "hand_gesture_model_v3.keras"
CLASSES_FILE = MODEL_DIR / "gesture_classes_v3.npy"

EPOCHS = 35
BATCH_SIZE = 128

np.random.seed(42)
tf.random.set_seed(42)

# Загружаем последовательности
print("Loading training data...")

data = np.load(DATA_FILE)

X = data["X"].astype(np.float32)
labels = data["y"]

print("Sequences:", len(X))
print("Input shape:", X.shape)

# Кодируем классы
encoder = LabelEncoder()
y = encoder.fit_transform(labels)

print("Classes:", list(encoder.classes_))
print("Number of classes:", len(encoder.classes_))

# Разделяем обучение и валидацию
train_idx, val_idx = train_test_split(
    np.arange(len(X)),
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train = X[train_idx]
X_val = X[val_idx]

y_train = y[train_idx]
y_val = y[val_idx]

print("\nTraining sequences:", len(X_train))
print("Validation sequences:", len(X_val))

del X, y, data

# Балансируем классы
class_ids = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=class_ids,
    y=y_train
)

class_weights = dict(zip(class_ids, weights))

print("\nClass weights:")
for class_id, weight in class_weights.items():
    print(encoder.classes_[class_id], round(weight, 3))

# Нормализация координат
normalizer = tf.keras.layers.Normalization(axis=-1)

normalizer.adapt(
    X_train.reshape(-1, 63)
)

# Создаём LSTM-модель
model = tf.keras.Sequential([
    tf.keras.Input(shape=(30, 63)),

    normalizer,

    tf.keras.layers.LSTM(
        64,
        return_sequences=False
    ),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(
        len(encoder.classes_),
        activation="softmax"
    )
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Остановка при отсутствии улучшений
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001
    )
]

# Обучение
print("\nStarting LSTM training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# Сохраняем модель
model.save(MODEL_FILE)
np.save(CLASSES_FILE, encoder.classes_)

best_epoch = np.argmin(history.history["val_loss"]) + 1

print("\nTRAINING COMPLETED")
print("Best epoch:", best_epoch)

print(
    "Best validation accuracy:",
    round(max(history.history["val_accuracy"]) * 100, 2),
    "%"
)

print("\nModel saved:", MODEL_FILE)
print("Classes saved:", CLASSES_FILE)
