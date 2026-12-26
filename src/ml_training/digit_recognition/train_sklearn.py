import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from sklearn.decomposition import PCA
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.svm import SVC

# Wczytujemy wbudowany zbiór: 1797 obrazków cyfr 0-9, każdy ma 8x8 pikseli.
# Piksel to liczba od 0 (czarny) do 16 (biały).
digits = datasets.load_digits()

# X to dane wejściowe, tabela (1797, 64): jeden wiersz = jeden obrazek rozwinięty w listę 64 pikseli.
X = digits.data
# y to prawidłowe odpowiedzi: jaka cyfra jest na każdym obrazku.
y = digits.target

# Dzielimy dane: 80% do nauki (train), 20% odkładamy do sprawdzenia (test).
# random_state=42: podział jest losowy, ale za każdym razem taki sam.
# stratify=y: w obu częściach są podobne proporcje poszczególnych cyfr.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Sprawdzamy rozmiary: 1437 obrazków do nauki i 360 do testu, każdy po 64 piksele.
print("Train:", X_train.shape, y_train.shape)
print("Test:", X_test.shape, y_test.shape)

# Tworzymy model SVC z domyślnymi ustawieniami. Szuka on granic, które rozdzielają cyfry.
model = SVC()
# Uczenie: model dostaje obrazki razem z prawidłowymi odpowiedziami.
model.fit(X_train, y_train)

# score liczy accuracy, czyli jaka część odpowiedzi była poprawna.
# Wynik na train dużo wyższy niż na test oznaczałby przeuczenie (model zapamiętał przykłady).
print("Accuracy train:", model.score(X_train, y_train))
print("Accuracy test:", model.score(X_test, y_test))

# Walidacja krzyżowa: dzielimy train na 5 części, uczymy na 4 i sprawdzamy na piątej, 5 razy.
# Średnia z 5 wyników jest pewniejsza niż wynik z jednego podziału.
scores = cross_val_score(model, X_train, y_train, cv=5)
# mean = średnia, std = jak bardzo wyniki różnią się między częściami, folds = 5 osobnych wyników.
print(f"Cross-validation (5 folds): mean {scores.mean():.3f}, std {scores.std():.3f}, folds {scores.round(3)}")

# Ustawienia do sprawdzenia: 3 wartości C x 4 wartości gamma = 12 kombinacji.
param_grid = {
    # C: jak mocno model jest karany za błędy na danych treningowych.
    "C": [1, 10, 100],
    # gamma: jak daleko sięga wpływ jednego przykładu. Mała = gładkie granice, duża = poszarpane.
    # "scale" to wartość domyślna, wyliczana z danych.
    "gamma": ["scale", 0.01, 0.001, 0.0001],
}

# GridSearchCV ocenia każdą kombinację walidacją krzyżową (cv=5).
grid = GridSearchCV(SVC(), param_grid, cv=5)
# Sprawdza wszystkie kombinacje, a potem uczy najlepszą na całym zbiorze train.
# Dzięki temu grid działa dalej jak zwykły model (ma predict i score).
grid.fit(X_train, y_train)

# Najlepsze ustawienia, ich średni wynik z walidacji i wynik na danych testowych.
print("Best params:", grid.best_params_)
print(f"Best cross-validation accuracy: {grid.best_score_:.3f}")
print(f"Tuned accuracy test: {grid.score(X_test, y_test):.3f}")

# AUGMENTACJA: uczymy model na kopiach cyfr przesuniętych w lewo i w prawo.
# SVC porównuje piksele z tego samego miejsca, więc przesunięta cyfra jest dla niego
# zupełnie innym obrazkiem. Musi zobaczyć takie przykłady w treningu.
def shift_images(X, dx=0, dy=0):
    """Przesuwa obrazki 8x8 o dx pikseli w prawo i dy w dół (najwyżej o 2), puste miejsce jest czarne."""
    # reshape składa listę 64 liczb z powrotem w obrazek 8x8 (-1 = liczbę obrazków policz sam).
    # np.pad dokleja czarną ramkę szerokości 2 pikseli, więc powstaje obrazek 12x12.
    padded = np.pad(X.reshape(-1, 8, 8), ((0, 0), (2, 2), (2, 2)))
    # Wycinamy okno 8x8. Dla dx=0 i dy=0 to dokładnie środek, czyli oryginalny obrazek.
    # Okno przesunięte w lewo daje cyfrę przesuniętą w prawo, stąd minus przy dx i dy.
    # Na końcu rozwijamy obrazek z powrotem w 64 liczby, bo tego oczekuje model.
    return padded[:, 2 - dy : 10 - dy, 2 - dx : 10 - dx].reshape(-1, 64)


# Przesunięcia: -2 = o 2 piksele w lewo (lub w górę), 0 = bez zmian, 2 = o 2 w prawo (lub w dół).
shifts = [-2, -1, 0, 1, 2]
# Robimy 5 wersji zbioru train i układamy jedna pod drugą: 1437 x 5 = 7185 obrazków.
# Przesuwamy tylko train. Kopie danych testowych w treningu zawyżyłyby wynik (data leakage).
X_train_aug = np.vstack([shift_images(X_train, dx) for dx in shifts])
# Powtarzamy odpowiedzi 5 razy, bo przesunięta trójka to nadal trójka.
y_train_aug = np.tile(y_train, len(shifts))
print("Augmented train:", X_train_aug.shape, y_train_aug.shape)

# Nowy model z najlepszymi ustawieniami. ** zamienia słownik na argumenty: SVC(C=..., gamma=...).
aug_model = SVC(**grid.best_params_)
# Uczymy go na powiększonym zbiorze.
aug_model.fit(X_train_aug, y_train_aug)

# Porównujemy oba modele na cyfrach testowych przesuniętych w poziomie.
for dx in shifts:
    X_test_shifted = shift_images(X_test, dx)
    print(f"Horizontal shift {dx:+d}: without augmentation {grid.score(X_test_shifted, y_test):.3f}, with augmentation {aug_model.score(X_test_shifted, y_test):.3f}")

# To samo w pionie. Takich przesunięć aug_model nie widział w treningu, więc sobie z nimi nie radzi.
for dy in shifts:
    X_test_shifted = shift_images(X_test, dy=dy)
    print(f"Vertical shift {dy:+d}: without augmentation {grid.score(X_test_shifted, y_test):.3f}, with augmentation {aug_model.score(X_test_shifted, y_test):.3f}")

# WYKRES: jak gamma zmienia granice między cyframi.
# To uproszczenie: 64 wymiarów nie da się narysować, więc bierzemy 3 cyfry i ściskamy je do 2 liczb.
# Modele z wykresu to nie te same modele, które oceniamy wyżej.
# Cyfry na wykresie i ich kolory.
shown = [3, 8, 9]
colors = ["tab:blue", "tab:orange", "tab:green"]
# Maski True/False: wybierają tylko obrazki z cyframi 3, 8 i 9.
train_mask = np.isin(y_train, shown)
test_mask = np.isin(y_test, shown)

# PCA zamienia 64 piksele na 2 liczby tak, żeby zachować jak najwięcej różnic między obrazkami.
pca = PCA(n_components=2)
# fit_transform: PCA uczy się przekształcenia na train i od razu je stosuje.
X_train_2d = pca.fit_transform(X_train[train_mask])
# transform: na test tylko stosujemy to samo przekształcenie, niczego się z niego nie ucząc.
X_test_2d = pca.transform(X_test[test_mask])

# Trzy wykresy obok siebie, po jednym dla każdej wartości gamma.
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))

for ax, gamma in zip(axes, [0.001, 0.01, 0.5]):
    # Uczymy osobny model na danych ściśniętych do 2 liczb.
    model_2d = SVC(C=10, gamma=gamma).fit(X_train_2d, y_train[train_mask])
    # Kolor tła pokazuje, jaką cyfrę model wybrałby w danym miejscu wykresu.
    DecisionBoundaryDisplay.from_estimator(
        model_2d, X_train_2d, response_method="predict", multiclass_colors=colors, alpha=0.3, grid_resolution=300, ax=ax
    )
    # Rysujemy przykłady treningowe: jedna kropka = jeden obrazek, kolor = prawdziwa cyfra.
    for digit, color in zip(shown, colors):
        points = X_train_2d[y_train[train_mask] == digit]
        ax.scatter(points[:, 0], points[:, 1], color=color, edgecolor="black", linewidth=0.4, s=22, label=str(digit))
    # Wyniki do tytułu. Bardzo wysoki train i niższy test to znak przeuczenia.
    train_score = model_2d.score(X_train_2d, y_train[train_mask])
    test_score = model_2d.score(X_test_2d, y_test[test_mask])
    ax.set_title(f"gamma={gamma}\ntrain {train_score:.1%}, test {test_score:.1%}")

# Legenda wystarczy na pierwszym wykresie, bo kolory są wszędzie takie same.
axes[0].legend(title="Digit")
# Dopasowujemy odstępy i wyświetlamy okno. Skrypt może tu czekać, aż je zamkniesz.
plt.tight_layout()
plt.show()
