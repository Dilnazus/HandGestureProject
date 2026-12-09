
import numpy as np

files = [
    "data/processed/sequences_v3_train.npz",
    "data/processed/sequences_v3_test.npz"
]

for file in files:
    print("\nФАЙЛ:", file)

    data = np.load(file)

    X = data["X"]
    y = data["y"]

    print("Размер X:", X.shape)
    print("Размер y:", y.shape)
    print("Количество последовательностей:", len(X))
    print("Классы:", sorted(set(y)))

    print("Есть NaN:", np.isnan(X).any())
    print("Есть бесконечности:", np.isinf(X).any())

    print("\nКоличество примеров по классам:")

    for label in sorted(set(y)):
        print(label, ":", np.sum(y == label))
