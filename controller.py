import streamlit as st
from PIL import Image
from model import ImageClassifierModel


class AppController:
    def __init__(self):
        self._init_state()

    def _init_state(self):
        if "classifier" not in st.session_state:
            st.session_state.classifier = ImageClassifierModel()
        if "class_counter" not in st.session_state:
            st.session_state.class_counter = 2
        if "classes" not in st.session_state:
            st.session_state.classes = [
                {"id": 0, "name": "Class 1", "images": [], "uploader_key": 0},
                {"id": 1, "name": "Class 2", "images": [], "uploader_key": 0},
            ]
        if "training_done" not in st.session_state:
            st.session_state.training_done = False

    @property
    def classes(self):
        return st.session_state.classes

    @property
    def training_done(self):
        return st.session_state.training_done

    @property
    def class_names(self):
        return st.session_state.classifier.class_names

    def add_class(self):
        idx = st.session_state.class_counter
        st.session_state.class_counter += 1
        st.session_state.classes.append({
            "id": idx,
            "name": f"Class {len(st.session_state.classes) + 1}",
            "images": [],
            "uploader_key": 0,
        })
        st.session_state.training_done = False

    def delete_class(self, cls_id):
        if len(st.session_state.classes) <= 2:
            return
        st.session_state.classes = [c for c in st.session_state.classes if c["id"] != cls_id]
        st.session_state.classifier.model = None
        st.session_state.training_done = False

    def clear_class_samples(self, cls):
        cls["images"] = []
        cls["uploader_key"] += 1
        st.session_state.training_done = False

    def set_class_images(self, cls, uploaded_files):
        if uploaded_files:
            cls["images"] = [Image.open(f) for f in uploaded_files]

    def missing_classes(self):
        return [c["name"] for c in st.session_state.classes if len(c["images"]) == 0]

    def can_train(self):
        return len(self.classes) >= 2 and len(self.missing_classes()) == 0

    def train(self, epochs, batch_size, lr, val_split, on_epoch_end):
        clf = st.session_state.classifier
        X_train, y_train, X_val, y_val, class_names = clf.split_dataset(
            self.classes, val_split=val_split
        )
        val_data = (X_val, y_val) if X_val is not None else None
        clf.build(num_classes=len(self.classes), lr=lr)

        for epoch in range(epochs):
            metrics = clf.train_epoch(X_train, y_train, batch_size=batch_size, val_data=val_data)
            on_epoch_end(epoch + 1, epochs, metrics)

        clf.class_names = class_names
        st.session_state.training_done = True
        return len(X_train), (len(X_val) if X_val is not None else 0)

    def predict(self, pil_img):
        return st.session_state.classifier.predict(pil_img)