import tensorflow as tf

cifar = tf.keras.datasets.cifar100

(X_train, Y_train), (X_test, Y_test) = cifar.load_data()

# Normalizuojame duomenis
X_train = X_train / 255.0
X_test = X_test / 255.0

# Islyginame duomenis
Y_train = Y_train.flatten()
Y_test = Y_test.flatten()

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
    optimizer=tf.keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=['accuracy']
)

# Treniruojame
modelis.fit(
    X_train, Y_train,
    epochs=50,
    batch_size=128,
    validation_data = (X_test, Y_test),
    verbose=1
)

# Rezultatas
nuokrypis, tikslumas = modelis.evaluate(X_test, Y_test)
print(f"Tikslumas: {tikslumas*100:.2f}% \n")