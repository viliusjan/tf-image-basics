import argparse
import numpy as np
import tensorflow as tf

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--test", action="store_true", help="evaluate once on the official test set")
args = parser.parse_args()
tf.keras.utils.set_random_seed(args.seed)  # seeds python, numpy, tf

# Ikeliame duomenis ir priskiriame treniravimui ir testavimui
cifar = tf.keras.datasets.cifar10

(X_train, Y_train), (X_test, Y_test) = cifar.load_data()

# Normalizuojame duomenis t.y. paverciame nuo 0 iki 1
X_train = X_train / 255.0
X_test = X_test / 255.0

# Islyginame

Y_train = Y_train.flatten()
Y_test = Y_test.flatten()

# 2026: validacija is treniravimo aibes (5000), testas nenaudojamas mokymo metu
perm = np.random.permutation(len(X_train))
X_train, Y_train = X_train[perm], Y_train[perm]
X_val, Y_val = X_train[:5000], Y_train[:5000]
X_train, Y_train = X_train[5000:], Y_train[5000:]

# Duomenu papildymas

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

modelis = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(32,32, 3)),
    data_augmentation,

    # Pirmas blokas
    tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Dropout(0.25),


    # Antras blokas
    tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Dropout(0.25),

    # Trecias blokas
    tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Dropout(0.25),

    # Ketvirtas blokas
    tf.keras.layers.Conv2D(256, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(256, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Dropout(0.25),
    
    # Sujungti blokai
    tf.keras.layers.Flatten(), # Islygina i 1D masyva
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Paruosiame modeli kompiliavimui
modelis.compile(
    # 2026: Adam (tas pats lr 1e-3) su kosinusiniu mokymosi greicio mazinimu per visas epochas
    optimizer = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(
        1e-3, decay_steps=args.epochs * int(np.ceil(len(X_train) / 128)))),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Treniruojame modeli
modelis.fit(
    X_train, Y_train, # Duomenis treniravimui
    epochs=args.epochs, # Kiek epochu treniruosim
    batch_size = 128, # Greitesnis procesas
    validation_data = (X_val, Y_val),
    verbose = 1 # Rodo pazanga
)

# Validacijos tikslumas; testas tik viena karta su --test
_, val_acc = modelis.evaluate(X_val, Y_val, verbose=0)
print(f"Validacijos tikslumas: {val_acc*100:.2f}%")
if args.test:
    _, test_acc = modelis.evaluate(X_test, Y_test, verbose=0)
    print(f"TESTO tikslumas: {test_acc*100:.2f}%")
