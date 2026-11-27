# Bibliotekos
import argparse
import numpy as np
import tensorflow as tf

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--lr", type=float, default=0.1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--test", action="store_true", help="evaluate once on the official test set")
args = parser.parse_args()
np.random.seed(args.seed)

# 2026: oficialus MNIST padalijimas (60k train / 10k test) vietoj Kaggle CSV, kuriame nebuvo testo aibes
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# "randomizuojame" duomenis
perm = np.random.permutation(len(x_train))
x_train, y_train = x_train[perm].reshape(-1, 784), y_train[perm]

# Validacija: 5000 is treniravimo aibes (2026: buvo 1000 ir niekada nevertinama)
X_dev, Y_dev = x_train[:5000].T / 255.0, y_train[:5000]
X_train, Y_train = x_train[5000:].T / 255.0, y_train[5000:]
X_test, Y_test = x_test.reshape(-1, 784).T / 255.0, y_test

# Neuronų tinklas


# Parametrų inicializavimas - pradžios svoriai ir poslinkiai
def inicializuoti_parametrus():
    # 2026: He inicializacija ReLU sluoksniams vietoj * 0.01
    W1 = np.random.randn(50, 784) * np.sqrt(2 / 784)  # pirmo sluoksnio svoriai
    B1 = np.zeros((50, 1))  # Nuliniai poslinkiai pirmo sluoksnio
    W2 = np.random.randn(10, 50) * np.sqrt(2 / 50)  # antro sluoksnio svoriai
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
    vienas_karstas_Y = np.zeros((Y.size, 10))  # 2026: buvo Y.max() + 1, kas luzta, jei partijoje nera 9
    vienas_karstas_Y[np.arange(Y.size), Y] = 1
    vienas_karstas_Y = vienas_karstas_Y.T
    return vienas_karstas_Y


# ReLU išvestinė funkcija
def relu_isvestine(Z):
    return Z > 0


# Apskaičiuoja gradientus (atgalinis sklidimas)
def skaiciuoti_gradientus(Z1, A1, _, A2, W2, X, Y):  # 2026: buvo (Z1, A1, A2, _, ...), todel A2 gaudavo Z2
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
def treniruoti_tinkla(X, Y, epochu_skaicius, mokymosi_greitis):
    W1, B1, W2, B2 = inicializuoti_parametrus()  # Inicializuoja parametrus
    # 2026: mini-batch SGD per epochas vietoj viso rinkinio gradiento kiekvienoje iteracijoje
    for epocha in range(epochu_skaicius):
        perm = np.random.permutation(Y.size)
        for j in range(0, Y.size, args.batch_size):
            idx = perm[j : j + args.batch_size]
            Xb, Yb = X[:, idx], Y[idx]
            # Tiesinus perdavimas
            Z1, A1, Z2, A2 = tiesinus_perdavimas(W1, B1, W2, B2, Xb)
            # Gradientų skaičiavimas
            dW1, dB1, dW2, dB2 = skaiciuoti_gradientus(Z1, A1, Z2, A2, W2, Xb, Yb)
            # Parametrų atnaujinimas
            W1, B1, W2, B2 = atnaujinti_parametrus(
                W1, B1, W2, B2, dW1, dB1, dW2, dB2, mokymosi_greitis
            )

        # Kiekvienos epochos pažanga (treniravimo ir validacijos tikslumas)
        tr = skaiciuoti_tiksluma(daryti_prognoze(tiesinus_perdavimas(W1, B1, W2, B2, X)[3]), Y)
        va = skaiciuoti_tiksluma(daryti_prognoze(tiesinus_perdavimas(W1, B1, W2, B2, X_dev)[3]), Y_dev)
        print(f"Epocha {epocha + 1}: treniravimo {tr * 100:.2f}%, validacijos {va * 100:.2f}%")

    return W1, B1, W2, B2


# Treniruojame neuronų tinklą su mokymo duomenimis
W1, B1, W2, B2 = treniruoti_tinkla(X_train, Y_train, args.epochs, args.lr)


def ivertinti(X, Y):
    return skaiciuoti_tiksluma(daryti_prognoze(tiesinus_perdavimas(W1, B1, W2, B2, X)[3]), Y)


print(f"Validacijos tikslumas: {ivertinti(X_dev, Y_dev) * 100:.2f}%")
if args.test:  # tik viena karta, kai hiperparametrai jau parinkti pagal validacija
    print(f"TESTO tikslumas: {ivertinti(X_test, Y_test) * 100:.2f}%")
