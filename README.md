# machine-learning-training1

Ćwiczenia z kursu [Machine Learning Bootcamp w języku Python](https://www.udemy.com/course/machine-learning-bootcamp-w-jezyku-python).

## Struktura

- `src/ml_training/` — kod (moduły per sekcja kursu)
- `tests/` — testy (lustrzana struktura do `src/`)

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dodawanie bibliotek

`pip install <pakiet>` sam z siebie nie zapisuje niczego do `requirements.txt` — trzeba to zrobić ręcznie:

```
pip install numpy pandas scikit-learn
```

i dopisać nazwy pakietów do `requirements.txt`, np.:

```
numpy
pandas
scikit-learn
```

## Testy

```
pytest
```
