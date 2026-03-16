import tensorflow as tf

img_size = (64,64)
batch_size = 32

train = tf.keras.preprocessing.image_dataset_from_directory(
    "color_dataset",
    image_size=img_size,
    batch_size=batch_size
)

class_names = train.class_names
print("Colors:", class_names)

model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32,3,activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64,3,activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128,activation="relu"),
    tf.keras.layers.Dense(len(class_names),activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(train, epochs=8)

model.save("color_model.h5")