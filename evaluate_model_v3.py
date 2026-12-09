
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Пути
TEST_FILE = "data/processed/sequences_v3_test.npz"
MODEL_FILE = "models/hand_gesture_model_v3.keras"
CLASSES_FILE = "models/gesture_classes_v3.npy"

# Загружаем тестовые данные
print("Loading test data...")

data = np.load(TEST_FILE)

X_test = data["X"].astype(np.float32)
labels = data["y"]

classes = np.load(CLASSES_FILE, allow_pickle=True)

class_to_id = {
    name: i for i, name in enumerate(classes)
}

y_test = np.array([
    class_to_id[label] for label in labels
])

print("Test sequences:", len(X_test))
print("Input shape:", X_test.shape)
print("Classes:", list(classes))

# Загружаем модель
print("\nLoading model...")

model = tf.keras.models.load_model(MODEL_FILE)

# Предсказания
print("\nEvaluating model...")

predictions = model.predict(
    X_test,
    batch_size=128,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

# Общие результаты
accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(
    y_test, y_pred, average="macro"
)
weighted_f1 = f1_score(
    y_test, y_pred, average="weighted"
)

print("\nFINAL V3 TEST RESULTS")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1:", round(macro_f1, 4))
print("Weighted F1:", round(weighted_f1, 4))

# Результаты по каждому классу
print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(classes)),
    target_names=classes,
    zero_division=0
))

# Матрица ошибок
print("\nCONFUSION MATRIX")

print(confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(classes))
))
