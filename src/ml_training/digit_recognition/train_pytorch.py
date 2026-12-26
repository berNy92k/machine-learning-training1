import numpy as np
import torch
from sklearn import datasets
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

# Ziarno losowości: sieć startuje z losowych wag, a dzięki temu wyniki są powtarzalne.
SEED = 42
torch.manual_seed(SEED)

# Wczytujemy ten sam zbiór co w train_sklearn.py: 1797 obrazków cyfr 8x8.
digits = datasets.load_digits()

# Bierzemy obrazki 8x8 i dodajemy wymiar kanału (1 = odcienie szarości).
# Uwaga, inna kolejność niż w Keras: (liczba obrazków, kanały, wysokość, szerokość).
# Dzielimy przez 16, żeby piksele miały wartości 0-1. Sieci uczą się wtedy sprawniej.
X = digits.images[:, np.newaxis].astype("float32") / 16
# Prawidłowe odpowiedzi: cyfry 0-9.
y = digits.target

# Ten sam podział co w train_sklearn.py, więc wyniki można porównywać.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# W PyTorch sieć to klasa dziedzicząca po nn.Module.
# __init__ tworzy warstwy, a forward mówi, jak dane przez nie przechodzą.
# Budowa jest taka sama jak w train_tensorflow.py.
class DigitCNN(nn.Module):
    def __init__(self):
        # Uruchamia konstruktor nn.Module. Bez tego PyTorch nie zarejestruje warstw.
        super().__init__()
        # Warstwy ułożone po kolei, wynik jednej trafia do następnej.
        self.layers = nn.Sequential(
            # 1 kanał na wejściu, 32 filtry 3x3, które uczą się wykrywać proste kształty, np. kreski.
            # padding=1 zachowuje rozmiar 8x8. Wynik: 32x8x8.
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            # ReLU zamienia wartości ujemne na 0. Dzięki temu sieć uczy się też zależności nieliniowych.
            nn.ReLU(),
            # 64 filtry łączą proste kształty w bardziej złożone, np. łuki i rogi. Wynik: 64x8x8.
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            # Z każdego kwadratu 2x2 zostaje największa wartość. Wynik: 64x4x4.
            nn.MaxPool2d(2),
            # Rozwijamy 64x4x4 w jedną listę 1024 liczb.
            nn.Flatten(),
            # Podczas uczenia losowo zerujemy połowę wartości, co ogranicza przeuczenie.
            nn.Dropout(0.5),
            # 10 wyjść, po jednym na cyfrę (odpowiednik Dense w Keras).
            # Nie ma tu softmax, bo CrossEntropyLoss niżej liczy go sam.
            nn.Linear(64 * 4 * 4, 10),
        )

    def forward(self, x):
        # Przepuszczamy obrazki przez wszystkie warstwy. Wywołuje się to przez model(x).
        return self.layers(x)


# Tworzymy sieć i wypisujemy jej warstwy.
model = DigitCNN()
print(model)

# Zamieniamy tablice numpy na tensory (tablice PyTorcha) i łączymy obrazki z odpowiedziami.
train_data = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
# DataLoader podaje dane paczkami po 32 obrazki. shuffle=True miesza je w każdej epoce.
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
# Miara błędu: im mniejsze prawdopodobieństwo sieć daje dobrej cyfrze, tym większy błąd.
loss_fn = nn.CrossEntropyLoss()


# Uczenie sieci. W Keras całą tę funkcję zastępuje model.fit().
def train(model, loader, epochs):
    # Adam to algorytm, który poprawia wagi. lr (learning rate) to wielkość kroku.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # Tryb uczenia: włącza Dropout.
    model.train()
    # Jedna epoka to jedno przejście przez cały zbiór train.
    for epoch in range(epochs):
        # Tu sumujemy błąd z całej epoki, żeby go na końcu wypisać.
        total_loss = 0.0
        # Bierzemy kolejne paczki: 45 na epokę.
        for X_batch, y_batch in loader:
            # 1. Zerujemy gradienty z poprzedniej paczki, bo PyTorch domyślnie je sumuje.
            optimizer.zero_grad()
            # 2. Sieć zgaduje cyfry, a loss_fn liczy, jak bardzo się pomyliła.
            loss = loss_fn(model(X_batch), y_batch)
            # 3. Liczymy gradienty, czyli w którą stronę zmienić każdą wagę, żeby błąd zmalał.
            loss.backward()
            # 4. Poprawiamy wagi o mały krok.
            optimizer.step()
            # loss to średnia z paczki, więc mnożymy ją przez liczbę obrazków (ostatnia paczka jest mniejsza).
            total_loss += loss.item() * len(X_batch)
        # Średni błąd w epoce. Powinien z czasem maleć. Wypisujemy go co 10 epok.
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}: loss {total_loss / len(loader.dataset):.4f}")


# Uczymy pierwszą sieć na zwykłych, wyśrodkowanych cyfrach.
train(model, train_loader, epochs=30)


def accuracy(model, X, y):
    # Tryb sprawdzania: wyłącza Dropout.
    model.eval()
    # Nie uczymy się tutaj, więc gradienty są niepotrzebne. Oszczędza to czas i pamięć.
    with torch.no_grad():
        # Sieć daje 10 wyników na obrazek. argmax wybiera cyfrę z najwyższym.
        predicted = model(torch.from_numpy(X)).argmax(dim=1).numpy()
    # Porównanie daje True/False, a średnia z nich to część poprawnych odpowiedzi.
    return (predicted == y).mean()


def shift_images(X, dx=0, dy=0):
    """Przesuwa obrazki o dx pikseli w prawo i dy w dół (najwyżej o 2), puste miejsce jest czarne."""
    # Doklejamy czarną ramkę 2 pikseli do wysokości i szerokości: 8x8 -> 12x12.
    # Liczby obrazków i kanałów nie zmieniamy, stąd dwa razy (0, 0) na początku.
    padded = np.pad(X, ((0, 0), (0, 0), (2, 2), (2, 2)))
    # Wycinamy okno 8x8. Okno przesunięte w lewo daje cyfrę przesuniętą w prawo, stąd minus.
    return padded[:, :, 2 - dy : 10 - dy, 2 - dx : 10 - dx]


# Wynik na danych, które sieć widziała (train), i na nowych (test).
print(f"Accuracy train: {accuracy(model, X_train, y_train):.3f}")
print(f"Accuracy test: {accuracy(model, X_test, y_test):.3f}")


# AUGMENTACJA: uczymy drugą sieć na cyfrach losowo przesuwanych na bieżąco.
# Inaczej niż w train_tensorflow.py nie robimy 25 kopii przed uczeniem. Obrazków jest nadal 1437,
# ale za każdym razem, gdy sieć po któryś sięga, dostaje go w nowym, wylosowanym położeniu.


# Dataset mówi PyTorchowi, skąd brać dane. Potrzebuje trzech metod: __init__, __len__ i __getitem__.
class RandomShiftDigits(Dataset):
    def __init__(self, X, y):
        # Raz doklejamy czarną ramkę 2 pikseli z każdej strony: 8x8 -> 12x12.
        self.X = torch.from_numpy(np.pad(X, ((0, 0), (0, 0), (2, 2), (2, 2))))
        self.y = torch.from_numpy(y)

    def __len__(self):
        # Liczba obrazków w zbiorze.
        return len(self.X)

    def __getitem__(self, i):
        # DataLoader wywołuje tę metodę dla każdego obrazka w każdej epoce.
        # Losujemy, od którego wiersza i kolumny zacząć okno 8x8: od 0 do 4, gdzie 2 to środek (bez przesunięcia).
        top, left = torch.randint(0, 5, (2,)).tolist()
        # Wycinamy okno. Odpowiedź się nie zmienia, bo przesunięta trójka to nadal trójka.
        return self.X[i, :, top : top + 8, left : left + 8], self.y[i]


# Przesuwamy tylko train. Danych testowych nie używamy w nauce.
aug_loader = DataLoader(RandomShiftDigits(X_train, y_train), batch_size=32, shuffle=True)

# Nowa sieć o tej samej budowie, z nowymi losowymi wagami. Pierwsza zostaje do porównania.
aug_model = DigitCNN()
# Więcej epok niż wcześniej, bo w jednej epoce sieć widzi każdą cyfrę tylko w jednym z 25 położeń.
train(aug_model, aug_loader, epochs=100)

# Porównujemy obie sieci na tych samych cyfrach testowych.
print(f"Test: without augmentation {accuracy(model, X_test, y_test):.3f}, with augmentation {accuracy(aug_model, X_test, y_test):.3f}")

for shift in [-2, -1, 1, 2]:
    # Te same cyfry przesunięte w poziomie i w pionie.
    for name, X_shifted in [("Horizontal", shift_images(X_test, dx=shift)), ("Vertical", shift_images(X_test, dy=shift))]:
        before = accuracy(model, X_shifted, y_test)
        after = accuracy(aug_model, X_shifted, y_test)
        print(f"{name} shift {shift:+d}: without augmentation {before:.3f}, with augmentation {after:.3f}")
