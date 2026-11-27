import argparse
import numpy as np
import tensorflow as tf

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--test", action="store_true", help="evaluate once on the official test set")
args = parser.parse_args()
tf.keras.utils.set_random_seed(args.seed)  # seeds python, numpy, tf

cifar = tf.keras.datasets.cifar100

(X_train, Y_train), (X_test, Y_test) = cifar.load_data()

# Normalizuojame duomenis
X_train = X_train / 255.0
X_test = X_test / 255.0

# Islyginame duomenis
Y_train = Y_train.flatten()
Y_test = Y_test.flatten()

# 2026: validacija is treniravimo aibes (5000), testas nenaudojamas mokymo metu
perm = np.random.permutation(len(X_train))
X_train, Y_train = X_train[perm], Y_train[perm]
X_val, Y_val = X_train[:5000], Y_train[:5000]
X_train, Y_train = X_train[5000:], Y_train[5000:]

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),

])

# Modelis

modelis = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(32, 32, 3)),
    data_augmentation,

    # Pirmas blokas
    tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Dropout(0.25),

    # Antras blokas
    tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Dropout(0.25),

    # Trecias blokas
    tf.keras.layers.Conv2D(256, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(256, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Dropout(0.25),

    # Ketvirtas blokas
    tf.keras.layers.Conv2D(512, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(512, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Dropout(0.25),

    # Sujungti visus
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(1024, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(100, activation='softmax')

])

# Kompiliuojame modeli
modelis.compile(
    # 2026: tas pats AdamW, bet lr 1e-3 kosinusiskai mazinamas iki 0 per --epochs
    optimizer=tf.keras.optimizers.AdamW(learning_rate=tf.keras.optimizers.schedules.CosineDecay(
        1e-3, decay_steps=args.epochs * int(np.ceil(len(X_train) / 128))), weight_decay=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=['accuracy']
)

# Treniruojame
modelis.fit(
    X_train, Y_train,
    epochs=args.epochs,
    batch_size=128,
    validation_data = (X_val, Y_val),
    verbose=1
)

# Validacijos tikslumas; testas tik viena karta su --test
_, val_acc = modelis.evaluate(X_val, Y_val, verbose=0)
print(f"Validacijos tikslumas: {val_acc*100:.2f}%")
if args.test:
    _, test_acc = modelis.evaluate(X_test, Y_test, verbose=0)
    print(f"TESTO tikslumas: {test_acc*100:.2f}%")
