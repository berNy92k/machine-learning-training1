import keras
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

# Nazwy klas. Odpowiedzi w zbiorze to liczby 0-9, a nazwa klasy nr 3 to CLASS_NAMES[3], czyli "Dress".
CLASS_NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]

# Fashion MNIST: 60 000 zdjęć ubrań do nauki i 10 000 do testu. Podział jest gotowy, nie robimy train_test_split.
# Keras służy tu tylko do pobrania danych: raz z internetu, potem z dysku.
(images_train, y_train), (images_test, y_test) = keras.datasets.fashion_mnist.load_data()
print("Train:", images_train.shape, "Test:", images_test.shape)

# Oglądamy pierwsze 10 zdjęć z nazwami klas.
fig, axes = plt.subplots(2, 5, figsize=(10, 5))
for ax, image, label in zip(axes.flat, images_train[:10], y_train[:10]):
    ax.imshow(image, cmap="gray")
    ax.set_title(CLASS_NAMES[label])
    ax.axis("off")
plt.tight_layout()
plt.show()

# SVC potrzebuje listy liczb, więc rozwijamy obrazek 28x28 w 784 piksele.
# Piksele mają tu wartości 0-255 (w load_digits było 0-16), dlatego dzielimy przez 255, żeby były w zakresie 0-1.
X_train = images_train.reshape(-1, 784) / 255
X_test = images_test.reshape(-1, 784) / 255

# Czas uczenia SVC rośnie dużo szybciej niż liczba przykładów: 2 razy więcej zdjęć to prawie 4 razy dłużej.
# Uczymy więc na pierwszych 10 000 zdjęć, a ustawienia dobieramy na jeszcze mniejszej części: 3000.
# Dla porównania, te same ustawienia (C=10, gamma="scale") na teście:
#   10 000 zdjęć: 86,7%
#   60 000 zdjęć: 90,0% (samo uczenie trwało ok. 3,5 minuty z cache_size=2000)
N_TRAIN = 10_000
N_GRID = 3_000

# Szukamy najlepszych C i gamma walidacją krzyżową: 6 kombinacji x 3 części = 18 treningów.
# n_jobs=4 liczy 4 treningi naraz.
param_grid = {
    "C": [1, 10],
    "gamma": ["scale", 0.01, 0.001],
}
grid = GridSearchCV(SVC(), param_grid, cv=3, n_jobs=4)
grid.fit(X_train[:N_GRID], y_train[:N_GRID])
print("Best params:", grid.best_params_)
print(f"Best cross-validation accuracy ({N_GRID} images): {grid.best_score_:.3f}")

# Uczymy model z najlepszymi ustawieniami na 10 000 zdjęć.
model = SVC(**grid.best_params_)
model.fit(X_train[:N_TRAIN], y_train[:N_TRAIN])

# Przewidujemy klasy wszystkich 10 000 zdjęć testowych. To najwolniejszy krok (ok. pół minuty).
# Accuracy liczymy z gotowych przewidywań, bo model.score() liczyłoby je drugi raz.
y_pred = model.predict(X_test)
print(f"Accuracy test: {accuracy_score(y_test, y_pred):.3f}")

# Macierz pomyłek: wiersz to prawdziwe ubranie, kolumna to odpowiedź modelu, poza przekątną są błędy.
fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=CLASS_NAMES, cmap="Blues", xticks_rotation=45, ax=ax)
ax.set_title("SVC")
plt.tight_layout()
plt.show()
