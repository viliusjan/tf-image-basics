# Bibliotekos
import numpy as np
import pandas as pd

# Nuskaitom treniravimo duomenis
duomenys = pd.read_csv("mnist_train.csv")

# Konvertuojame CSV
duomenys = np.array(duomenys)

# Eiles ir stulpeliai
m, n = duomenys.shape

# "randomizuojame" duomenis
np.random.shuffle(duomenys)

# Priskiriame duomenis
duomenys_dev = duomenys[0:1000].T

Y_dev = duomenys_dev[0]  # Eile
X_dev = duomenys_dev[1:n] / 255.0  # Normalizuojame duomenis, kad butu nuo 0 iki 1

duomenys_train = duomenys[1000:m].T

Y_train = duomenys_train[0]  # Eile
X_train = duomenys_train[1:n] / 255.0  # Normalizuojame duomenis, kad butu nuo 0 iki 1

# Neuronų tinklas


# Parametrų inicializavimas - pradžios svoriai ir poslinkiai
def inicializuoti_parametrus():
    W1 = np.random.randn(50, 784) * 0.01  # Maži atsitiktiniai svoriai pirmo sluoksnio
    B1 = np.zeros((50, 1))  # Nuliniai poslinkiai pirmo sluoksnio
    W2 = np.random.randn(10, 50) * 0.01  # Maži atsitiktiniai svoriai antro sluoksnio
    B2 = np.zeros((10, 1))  # Nuliniai poslinkiai antro sluoksnio
    return W1, B1, W2, B2


# ReLU aktyvacijos funkcija - grąžina maksimumą tarp 0 ir Z
def ReLU(Z):
    return np.maximum(0, Z)


# Softmax funkcija - konvertuoja į tikimybes
def softmax(Z):
    A = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return A / np.sum(A, axis=0, keepdims=True)


# Tiesinis perėjimas per tinklą - apskaičiuoja išėjimą
def tiesinus_perdavimas(W1, B1, W2, B2, X):
    Z1 = W1.dot(X) + B1  # Pirmo sluoksnio linijinė kombinacija
    A1 = ReLU(Z1)  # Pirmo sluoksnio aktyvacija
    Z2 = W2.dot(A1) + B2  # Antro sluoksnio linijinė kombinacija
    A2 = softmax(Z2)  # Galutinis išėjimas (tikimybės)
    return Z1, A1, Z2, A2


# Konvertuoja klasių etiketes į one-hot formatą
def vienas_karštas(Y):
    vienas_karstas_Y = np.zeros((Y.size, Y.max() + 1))
    vienas_karstas_Y[np.arange(Y.size), Y] = 1
    vienas_karstas_Y = vienas_karstas_Y.T
    return vienas_karstas_Y


# ReLU išvestinė funkcija
def relu_isvestine(Z):
    return Z > 0


# Apskaičiuoja gradientus (atgalinis sklidimas)
def skaiciuoti_gradientus(Z1, A1, A2, _, W2, X, Y):
    m = Y.size  # Pavyzdžių skaičius
    vienas_karstas_Y = vienas_karštas(Y)  # Konvertuoja etiketes
    dZ2 = A2 - vienas_karstas_Y  # Paskutinio sluoksnio klaida
    dW2 = 1 / m * dZ2.dot(A1.T)  # Antrojo sluoksnio svorių gradientas
    dB2 = (
        1 / m * np.sum(dZ2, axis=1, keepdims=True)
    )  # Antrojo sluoksnio poslinkių gradientas
    dZ1 = W2.T.dot(dZ2) * relu_isvestine(Z1)  # Pirmojo sluoksnio klaida
    dW1 = 1 / m * dZ1.dot(X.T)  # Pirmojo sluoksnio svorių gradientas
    dB1 = (
        1 / m * np.sum(dZ1, axis=1, keepdims=True)
    )  # Pirmojo sluoksnio poslinkių gradientas
    return dW1, dB1, dW2, dB2


# Atnaujina parametrus pagal gradientus
def atnaujinti_parametrus(W1, B1, W2, B2, dW1, dB1, dW2, dB2, mokymosi_greitis):
    W1 = W1 - mokymosi_greitis * dW1  # Atnaujina pirmo sluoksnio svorius
    W2 = W2 - mokymosi_greitis * dW2  # Atnaujina antro sluoksnio svorius
    B1 = B1 - mokymosi_greitis * dB1  # Atnaujina pirmo sluoksnio poslinkius
    B2 = B2 - mokymosi_greitis * dB2  # Atnaujina antro sluoksnio poslinkius
    return W1, B1, W2, B2


# Daro prognozę - grąžina klasę su didžiausia tikimybe
def daryti_prognoze(A2):
    return np.argmax(A2, 0)


# Apskaičiuoja tikslumą - teisingų prognozių procentas
def skaiciuoti_tiksluma(prognozes, Y):
    return np.sum(prognozes == Y) / Y.size


# Pagrindinis mokymo ciklas - treniruoja neuronų tinklą
def treniruoti_tinkla(X, Y, iteraciju_skaicius, mokymosi_greitis):
    W1, B1, W2, B2 = inicializuoti_parametrus()  # Inicializuoja parametrus
    for i in range(iteraciju_skaicius):
        # Tiesinus perdavimas
        Z1, A1, Z2, A2 = tiesinus_perdavimas(W1, B1, W2, B2, X)
        # Gradientų skaičiavimas
        dW1, dB1, dW2, dB2 = skaiciuoti_gradientus(Z1, A1, Z2, A2, W2, X, Y)
        # Parametrų atnaujinimas
        W1, B1, W2, B2 = atnaujinti_parametrus(
            W1, B1, W2, B2, dW1, dB1, dW2, dB2, mokymosi_greitis
        )

        # Kas 100 iteracijų išveda pažangą
        if i % 100 == 0:
            print(f"Iteracija: {i}")
            print(
                f"Tikslumas: {skaiciuoti_tiksluma(daryti_prognoze(A2), Y) * 100:.3f}%\n"
            )

    return W1, B1, W2, B2


# Treniruojame neuronų tinklą su mokymo duomenimis
W1, B1, W2, B2 = treniruoti_tinkla(X_train, Y_train, 1000, 0.1)
