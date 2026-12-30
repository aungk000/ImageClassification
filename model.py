import numpy as np
from tensorflow.keras.layers import Conv2D, Dense, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import RMSprop

INPUT_SHAPE = 200


class ImageClassifierModel:
    def __init__(self, input_shape=INPUT_SHAPE):
        self.input_shape = input_shape
        self.model = None
        self.class_names = []

    def preprocess_image(self, pil_img):
        img = pil_img.convert("RGB").resize((self.input_shape, self.input_shape))
        return np.array(img, dtype=np.float32) / 255.0

    def split_dataset(self, classes, val_split=0.2, seed=42):
        """Stratified per-class train/validation split."""
        X_train, y_train, X_val, y_val = [], [], [], []
        class_names = []
        rng = np.random.default_rng(seed)

        for label_idx, cls in enumerate(classes):
            class_names.append(cls["name"].strip() or f"Class {label_idx + 1}")
            imgs = list(cls["images"])
            rng.shuffle(imgs)

            n_val = int(round(len(imgs) * val_split)) if val_split > 0 else 0
            n_val = min(n_val, len(imgs) - 1) if len(imgs) >= 2 else 0

            for img in imgs[n_val:]:
                X_train.append(self.preprocess_image(img))
                y_train.append(label_idx)
            for img in imgs[:n_val]:
                X_val.append(self.preprocess_image(img))
                y_val.append(label_idx)

        X_train = np.array(X_train)
        y_train = np.array(y_train, dtype=np.int32)
        perm = rng.permutation(len(X_train))
        X_train, y_train = X_train[perm], y_train[perm]

        if X_val:
            X_val = np.array(X_val)
            y_val = np.array(y_val, dtype=np.int32)
        else:
            X_val, y_val = None, None

        return X_train, y_train, X_val, y_val, class_names

    def build(self, num_classes, lr=0.001):
        model = Sequential([
            Conv2D(32, (3, 3), activation="relu", input_shape=(self.input_shape, self.input_shape, 3)),
            MaxPooling2D(2, 2),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D(2, 2),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D(2, 2),
            Flatten(),
            Dense(512, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ])
        model.compile(
            optimizer=RMSprop(learning_rate=lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        self.model = model
        return model

    def train_epoch(self, X_train, y_train, batch_size, val_data=None):
        fit_kwargs = {
            "batch_size": min(batch_size, len(X_train)),
            "epochs": 1,
            "verbose": 0,
        }
        if val_data is not None:
            fit_kwargs["validation_data"] = val_data
        history = self.model.fit(X_train, y_train, **fit_kwargs)
        return {
            "acc": history.history["accuracy"][0],
            "loss": history.history["loss"][0],
            "val_acc": history.history["val_accuracy"][0] if val_data is not None else None,
            "val_loss": history.history["val_loss"][0] if val_data is not None else None,
        }

    def predict(self, pil_img):
        arr = np.expand_dims(self.preprocess_image(pil_img), axis=0)
        return self.model.predict(arr, verbose=0)[0]