import keras
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Ziarno losowości, żeby wyniki były powtarzalne.
SEED = 42
torch.manual_seed(SEED)

# Nazwy klas: odpowiedź 0 to "T-shirt", 1 to "Trouser" itd.
CLASS_NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]

# Keras służy tu tylko do pobrania danych, sieć jest w całości w PyTorch.
(X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()


def to_tensors(X, y):
    # Dodajemy wymiar kanału i zmieniamy piksele z 0-255 na 0-1.
    # Kształt w PyTorch: (liczba obrazków, kanały, wysokość, szerokość).
    X = torch.from_numpy(X[:, np.newaxis].astype("float32") / 255)
    # CrossEntropyLoss wymaga odpowiedzi jako liczb całkowitych int64.
    y = torch.from_numpy(y.astype("int64"))
    return X, y


X_train, y_train = to_tensors(X_train, y_train)
X_test, y_test = to_tensors(X_test, y_test)

# Ostatnie 6000 zdjęć odkładamy na walidację (w Keras robi to validation_split=0.1).
X_val, y_val = X_train[-6000:], y_train[-6000:]
X_train, y_train = X_train[:-6000], y_train[:-6000]


# Ta sama sieć co w train_tensorflow.py.
class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            # 32 filtry 3x3 patrzą na piksele i wykrywają proste rzeczy, np. kawałek brzegu. Wynik: 32x28x28.
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            # Zmniejszamy obraz o połowę. Wynik: 32x14x14.
            nn.MaxPool2d(2),
            # 64 filtry patrzą na wyniki pierwszej warstwy i mogą je łączyć. Widzą 8x8 pikseli zdjęcia. Wynik: 64x14x14.
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            # Drugie zmniejszenie. Wynik: 64x7x7.
            nn.MaxPool2d(2),
            # Rozwijamy w listę 3136 liczb.
            nn.Flatten(),
            # Ta warstwa widzi całe zdjęcie naraz i składa znalezione fragmenty w całość.
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            # W treningu losowo zerujemy połowę wartości, co ogranicza przeuczenie.
            nn.Dropout(0.5),
            # 10 wyjść, po jednym na rodzaj ubrania. softmax liczy za nas CrossEntropyLoss.
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.layers(x)


def predict(model, X):
    # Tryb sprawdzania: wyłącza Dropout. no_grad: nie liczymy gradientów, bo się tu nie uczymy.
    model.eval()
    with torch.no_grad():
        # Liczymy po 1000 zdjęć, bo wszystkie naraz zajęłyby dużo pamięci.
        # argmax wybiera klasę z najwyższym wynikiem.
        return torch.cat([model(batch).argmax(dim=1) for batch in X.split(1000)])


def accuracy(model, X, y):
    # Jaka część odpowiedzi jest poprawna.
    return (predict(model, X) == y).float().mean().item()


model = FashionCNN()
print(model)

# DataLoader podaje dane paczkami po 128 zdjęć i miesza je w każdej epoce.
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=128, shuffle=True)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 10
for epoch in range(EPOCHS):
    # Tryb uczenia włączamy w każdej epoce, bo predict() przełącza sieć w tryb sprawdzania.
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in train_loader:
        # 1. Zerujemy stare gradienty.
        optimizer.zero_grad()
        # 2. Sieć zgaduje, liczymy błąd.
        loss = loss_fn(model(X_batch), y_batch)
        # 3. Liczymy, w którą stronę zmienić wagi.
        loss.backward()
        # 4. Poprawiamy wagi.
        optimizer.step()
        total_loss += loss.item() * len(X_batch)
    # Po każdej epoce sprawdzamy sieć na danych walidacyjnych, a test zostaje na sam koniec.
    print(f"Epoch {epoch + 1}/{EPOCHS}: loss {total_loss / len(X_train):.4f}, val accuracy {accuracy(model, X_val, y_val):.3f}")

print(f"Accuracy train: {accuracy(model, X_train, y_train):.3f}")
print(f"Accuracy test: {accuracy(model, X_test, y_test):.3f}")

# Macierz pomyłek: wiersz to prawdziwe ubranie, kolumna to odpowiedź sieci.
fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay.from_predictions(y_test.numpy(), predict(model, X_test).numpy(), display_labels=CLASS_NAMES, cmap="Blues", xticks_rotation=45, ax=ax)
ax.set_title("PyTorch CNN")
plt.tight_layout()
plt.show()
