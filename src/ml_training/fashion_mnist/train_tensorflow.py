import keras
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

# Ziarno losowości, żeby wyniki były powtarzalne.
SEED = 42
keras.utils.set_random_seed(SEED)

# Nazwy klas: odpowiedź 0 to "T-shirt", 1 to "Trouser" itd.
CLASS_NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]

# 60 000 zdjęć do nauki i 10 000 do testu, każde 28x28 pikseli.
(X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

# Dodajemy wymiar kanału (1 = odcienie szarości) i zmieniamy piksele z 0-255 na 0-1.
# Kształt: (liczba obrazków, wysokość, szerokość, kanały).
X_train = X_train[..., np.newaxis].astype("float32") / 255
X_test = X_test[..., np.newaxis].astype("float32") / 255

model = keras.Sequential(
    [
        keras.Input(shape=(28, 28, 1)),
        # AUGMENTACJA: te dwie warstwy losowo zmieniają zdjęcia, więc w każdej epoce sieć widzi trochę inne.
        # Działają tylko podczas uczenia. Przy walidacji i teście wyłączają się same, tak jak Dropout.
        # Odbicie lustrzane lewo-prawo, w połowie przypadków. But skierowany w drugą stronę to nadal but
        # (przy cyfrach byłby to błąd, bo odbita trójka nie jest już trójką).
        keras.layers.RandomFlip("horizontal"),
        # Losowe przesunięcie do 2 pikseli w każdą stronę (2 z 28), puste miejsce jest czarne.
        keras.layers.RandomTranslation(2 / 28, 2 / 28, fill_mode="constant", fill_value=0.0),
        # 32 filtry 3x3 patrzą na piksele. Jeden widzi tylko 9 pikseli naraz, więc może wykryć
        # najwyżej coś prostego, np. kawałek brzegu. Wynik: 28x28x32.
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        # Zmniejszamy obraz o połowę. Wynik: 14x14x32.
        keras.layers.MaxPooling2D(2),
        # Taka sama warstwa, ale nie patrzy już na piksele, tylko na wyniki 32 filtrów z pierwszej.
        # Może je łączyć (np. dwa brzegi w róg) i widzi większy kawałek zdjęcia: 8x8 pikseli. Wynik: 14x14x64.
        keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        # Drugie zmniejszenie. Przy cyfrach 8x8 był jeden MaxPooling, tu obraz jest większy. Wynik: 7x7x64.
        keras.layers.MaxPooling2D(2),
        # Trzecia warstwa: 128 filtrów łączy wyniki drugiej i widzi jeszcze większy kawałek zdjęcia: 18x18 pikseli.
        # Nie dajemy po niej MaxPooling, bo obraz ma już tylko 7x7. Wynik: 7x7x128.
        keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
        # Rozwijamy 7x7x128 w listę 6272 liczb.
        keras.layers.Flatten(),
        # Ta warstwa widzi całe zdjęcie naraz i składa znalezione fragmenty w całość. Przy cyfrach jej nie było.
        keras.layers.Dense(128, activation="relu"),
        # W treningu losowo zerujemy 30% wartości, co ogranicza przeuczenie.
        # Wystarczy mniej niż 50%, bo przeuczenie ogranicza też augmentacja.
        keras.layers.Dropout(0.3),
        # 10 wyjść, po jednym na rodzaj ubrania. softmax zamienia je na prawdopodobieństwa.
        keras.layers.Dense(10, activation="softmax"),
    ]
)
model.summary()

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# Early stopping: uczenie zatrzymuje się samo, gdy sieć przestaje się poprawiać na danych walidacyjnych.
# - monitor="val_loss": patrzymy na błąd na walidacji (im mniejszy, tym lepiej),
# - patience=3: czekamy 3 epoki bez poprawy, bo pojedyncza gorsza epoka może być przypadkiem,
# - restore_best_weights=True: na koniec wracamy do wag z najlepszej epoki, a nie z ostatniej.
early_stopping = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

# epochs=30 to teraz tylko górna granica, zwykle uczenie skończy się wcześniej.
# validation_split=0.1: ostatnie 10% danych treningowych (6000 zdjęć) nie bierze udziału w nauce.
# Po każdej epoce sprawdzamy na nich sieć (val_accuracy), a test zostaje na sam koniec.
# batch_size=128: danych jest dużo, więc większe paczki przyspieszają uczenie.
history = model.fit(X_train, y_train, epochs=30, batch_size=128, validation_split=0.1, callbacks=[early_stopping], verbose=2)

# Najlepsza epoka to ta z najmniejszym val_loss (+1, bo Python liczy od 0, a epoki od 1).
best_epoch = np.argmin(history.history["val_loss"]) + 1
print(f"Stopped after epoch {len(history.history['val_loss'])}, best epoch: {best_epoch}")

# evaluate zwraca [loss, accuracy], więc [1] to accuracy.
print(f"Accuracy train: {model.evaluate(X_train, y_train, verbose=0)[1]:.3f}")
print(f"Accuracy test: {model.evaluate(X_test, y_test, verbose=0)[1]:.3f}")

# Sieć daje 10 prawdopodobieństw na zdjęcie, argmax wybiera klasę z najwyższym.
y_pred = model.predict(X_test, verbose=0).argmax(axis=1)

# Lewy wykres: jak rosło accuracy. Gdy train rośnie, a walidacja stoi, zaczyna się przeuczenie.
# Prawy: macierz pomyłek (wiersz = prawdziwe ubranie, kolumna = odpowiedź sieci).
fig, (ax_history, ax_matrix) = plt.subplots(1, 2, figsize=(16, 7))
epochs = range(1, len(history.history["accuracy"]) + 1)
ax_history.plot(epochs, history.history["accuracy"], marker="o", label="train")
ax_history.plot(epochs, history.history["val_accuracy"], marker="o", label="validation")
# Pionowa linia pokazuje epokę, z której pochodzą wagi sieci.
ax_history.axvline(best_epoch, color="gray", linestyle="--", label="best epoch")
ax_history.set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
ax_history.legend()
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=CLASS_NAMES, cmap="Blues", xticks_rotation=45, ax=ax_matrix)
ax_matrix.set_title("Keras CNN")
plt.tight_layout()
plt.show()
