import tensorflow as tf

# Ikeliame duomenis ir priskiriame treniravimui ir testavimui
cifar = tf.keras.datasets.cifar10

(X_train, Y_train), (X_test, Y_test) = cifar.load_data()

# Normalizuojame duomenis t.y. paverciame nuo 0 iki 1
X_train = X_train / 255.0
X_test = X_test / 255.0

# Islyginame

Y_train = Y_train.flatten()
Y_test = Y_test.flatten()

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
    optimizer = 'adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Treniruojame modeli
modelis.fit(
    X_train, Y_train, # Duomenis treniravimui
    epochs=20, # Kiek epochu treniruosim
    batch_size = 128, # Greitesnis procesas
    validation_data = (X_test, Y_test),
    verbose = 1 # Rodo pazanga
)

# Paziurime modelio tiksluma ir nuokrypi
loss, accuracy = modelis.evaluate(X_test, Y_test)
print(f"Tikslumas: {accuracy*100:.2f}% \n")



