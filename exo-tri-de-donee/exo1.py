from sklearn.datasets import make_classification, make_circles, make_moons
from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np

# 1. Dataset linéaire
X, y = make_classification(
    n_samples=1000, n_features=3, n_informative=2, 
    n_redundant=0, n_classes=2, random_state=42
)

# Visualisation
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis')
plt.title("Dataset linéaire")
plt.grid()

# Entraînement
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
clf = LogisticRegression(random_state=0).fit(X_train, y_train)
print(f"Score dataset linéaire: {clf.score(X_test, y_test):.3f}")

# 2. Make circles
X_circle, y_circle = make_circles(n_samples=1000, factor=0.3, noise=0.05, random_state=0)
plt.subplot(1, 3, 2)
plt.scatter(X_circle[:, 0], X_circle[:, 1], c=y_circle, cmap='viridis')
plt.title("Circles")
plt.grid()

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_circle, y_circle, random_state=0)
clf_circle = LogisticRegression(random_state=0).fit(X_train_c, y_train_c)
print(f"Score circles: {clf_circle.score(X_test_c, y_test_c):.3f}")

# 3. Make moons
X_moon, y_moon = make_moons(n_samples=1000, noise=0.05, random_state=0)
plt.subplot(1, 3, 3)
plt.scatter(X_moon[:, 0], X_moon[:, 1], c=y_moon, cmap='viridis')
plt.title("Moons")
plt.grid()

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_moon, y_moon, random_state=0)
clf_moon = LogisticRegression(random_state=0).fit(X_train_m, y_train_m)
print(f"Score moons: {clf_moon.score(X_test_m, y_test_m):.3f}")

plt.tight_layout()
plt.show()