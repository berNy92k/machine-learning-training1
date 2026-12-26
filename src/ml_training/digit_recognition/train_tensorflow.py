import keras
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split

# Ziarno losowości: sieć startuje z losowych wag, a dzięki temu wyniki są powtarzalne.
SEED = 42
keras.utils.set_random_seed(SEED)

# Wczytujemy ten sam zbiór co w train_sklearn.py: 1797 obrazków cyfr 8x8.
digits = datasets.load_digits()

# Bierzemy images (obrazki 8x8), a nie data (listy 64 liczb), bo CNN korzysta z układu pikseli.
# np.newaxis dodaje wymiar kanału: 1 = odcienie szarości (kolorowe zdjęcie miałoby 3).
# Kształt: (liczba obrazków, wysokość, szerokość, kanały).
# Dzielimy przez 16, żeby piksele miały wartości 0-1. Sieci uczą się wtedy sprawniej.
X = digits.images[..., np.newaxis].astype("float32") / 16
# Prawidłowe odpowiedzi: cyfry 0-9.
y = digits.target

# Ten sam podział co w train_sklearn.py, więc wyniki można porównywać.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Budujemy sieć. Sequential = warstwy ułożone po kolei, wynik jednej trafia do następnej.
model = keras.Sequential(
    [
        # Wejście: jeden obrazek 8x8 z 1 kanałem.
        keras.Input(shape=(8, 8, 1)),
        # 32 filtry 3x3 przesuwają się po obrazku i uczą się wykrywać proste kształty, np. kreski.
        # padding="same" zachowuje rozmiar 8x8. relu zamienia wartości ujemne na 0.
        # Wynik: 8x8x32.
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        # 64 filtry łączą proste kształty w bardziej złożone, np. łuki i rogi. Wynik: 8x8x64.
        keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        # Z każdego kwadratu 2x2 zostaje największa wartość. Wynik: 4x4x64.
        # Mniej liczb i trochę większa odporność na małe przesunięcia.
        keras.layers.MaxPooling2D(2),
        # Rozwijamy 4x4x64 w jedną listę 1024 liczb.
        keras.layers.Flatten(),
        # Podczas uczenia losowo zerujemy połowę wartości, co ogranicza przeuczenie.
        # Przy sprawdzaniu modelu Dropout jest wyłączony.
        keras.layers.Dropout(0.5),
        # 10 wyjść, po jednym na cyfrę. softmax zamienia je na prawdopodobieństwa o sumie 1.
        keras.layers.Dense(10, activation="softmax"),
    ]
)
# Wypisuje warstwy i liczbę wag, których sieć się uczy (tutaj 29 066).
model.summary()

# Ustawiamy sposób uczenia:
# - optimizer="adam": algorytm, który poprawia wagi,
# - loss: miara błędu, którą sieć zmniejsza ("sparse", bo odpowiedzi to zwykłe liczby 0-9),
# - metrics: dodatkowo pokazuj accuracy.
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
# Uczenie. epochs=30: sieć przechodzi przez cały zbiór train 30 razy.
# batch_size=32: poprawia wagi po każdych 32 obrazkach, czyli 45 razy w epoce.
model.fit(X_train, y_train, epochs=30, batch_size=32, verbose=2)


def accuracy(model, X, y):
    # evaluate zwraca [loss, accuracy], więc [1] to accuracy.
    return model.evaluate(X, y, verbose=0)[1]


def shift_images(X, dx=0, dy=0):
    """Przesuwa obrazki o dx pikseli w prawo i dy w dół (najwyżej o 2), puste miejsce jest czarne."""
    # Doklejamy czarną ramkę 2 pikseli do wysokości i szerokości: 8x8 -> 12x12.
    # Liczby obrazków i kanałów nie zmieniamy, stąd (0, 0) na początku i na końcu.
    padded = np.pad(X, ((0, 0), (2, 2), (2, 2), (0, 0)))
    # Wycinamy okno 8x8. Okno przesunięte w lewo daje cyfrę przesuniętą w prawo, stąd minus.
    return padded[:, 2 - dy : 10 - dy, 2 - dx : 10 - dx]


# Wynik na danych, które sieć widziała (train), i na nowych (test).
print(f"Accuracy train: {accuracy(model, X_train, y_train):.3f}")
print(f"Accuracy test: {accuracy(model, X_test, y_test):.3f}")

# AUGMENTACJA: uczymy drugą sieć na przesuniętych kopiach cyfr.
# Filtry znajdą kreskę w każdym miejscu, ale Flatten + Dense zapamiętują, gdzie ona była.
# Dlatego sieć musi zobaczyć w treningu cyfry w różnych położeniach.

# Wszystkie pary przesunięć: 5 w poziomie x 5 w pionie = 25 położeń, razem z (0, 0), czyli oryginałem.
shifts = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)]

# Robimy 25 wersji zbioru train i łączymy je w jeden: 1437 x 25 = 35 925 obrazków.
# Przesuwamy tylko train. Kopie danych testowych w treningu zawyżyłyby wynik (data leakage).
X_train_aug = np.concatenate([shift_images(X_train, dx, dy) for dx, dy in shifts])
# Powtarzamy odpowiedzi 25 razy, bo przesunięta trójka to nadal trójka.
y_train_aug = np.tile(y_train, len(shifts))
print("Augmented train:", X_train_aug.shape, y_train_aug.shape)

# clone_model tworzy sieć o tej samej budowie, ale z nowymi, losowymi wagami.
# Zaczyna więc naukę od zera, a pierwsza sieć zostaje bez zmian do porównania.
aug_model = keras.models.clone_model(model)
aug_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
# Wystarczy 5 epok zamiast 30, bo jedna epoka ma teraz 25 razy więcej obrazków.
aug_model.fit(X_train_aug, y_train_aug, epochs=5, batch_size=32, verbose=2)

# Porównujemy obie sieci na tych samych cyfrach testowych.
print(f"Test: without augmentation {accuracy(model, X_test, y_test):.3f}, with augmentation {accuracy(aug_model, X_test, y_test):.3f}")

for shift in [-2, -1, 1, 2]:
    # Te same cyfry przesunięte w poziomie i w pionie.
    for name, X_shifted in [("Horizontal", shift_images(X_test, dx=shift)), ("Vertical", shift_images(X_test, dy=shift))]:
        before = accuracy(model, X_shifted, y_test)
        after = accuracy(aug_model, X_shifted, y_test)
        print(f"{name} shift {shift:+d}: without augmentation {before:.3f}, with augmentation {after:.3f}")
