import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt

# --------------------------------------------------
# Sayfa Ayarları
# --------------------------------------------------
st.set_page_config(
    page_title="Cilt Tipi Sınıflandırma",
    page_icon="🧴",
    layout="centered"
)

st.title("🧴 Cilt Tipi Sınıflandırma")
st.write("EfficientNetB0 (Transfer Learning) modeli ile cilt tipi tahmini")

# --------------------------------------------------
# Sabitler
# --------------------------------------------------
IMG_SIZE = 224
CLASS_NAMES = ["dry", "normal", "oily"]

MODEL_PATH = Path(__file__).parent / "efficientnet_transfer_learning_final.keras"

# --------------------------------------------------
# Model Yükleme
# --------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

if not MODEL_PATH.exists():
    st.error(f"Model bulunamadı: {MODEL_PATH}")
    st.stop()

model = load_model()

# --------------------------------------------------
# Tahmin Fonksiyonu (ÇOK KRİTİK)
# --------------------------------------------------
def predict_image(model, pil_img):
    img = pil_img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    x = np.array(img, dtype=np.float32)
    x = tf.keras.applications.efficientnet.preprocess_input(x)
    x = np.expand_dims(x, axis=0)

    probs = model.predict(x, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    return CLASS_NAMES[pred_idx], probs[pred_idx], probs

# --------------------------------------------------
# Olasılık Grafiği (NUMPY HATASI YOK)
# --------------------------------------------------
def plot_probs(class_names, probs):
    fig, ax = plt.subplots()
    ax.bar(class_names, probs)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Olasılık")
    st.pyplot(fig)

# --------------------------------------------------
# Arayüz
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "Bir yüz/cilt görseli yükle",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Yüklenen Görsel", use_container_width=True)

    if st.button("🔍 Cilt Tipini Tahmin Et"):
        label, confidence, probs = predict_image(model, image)

        st.success(f"✅ Tahmin Edilen Cilt Tipi: **{label.upper()}**")
        st.info(f"🔎 Güven Skoru: **%{confidence*100:.2f}**")

        st.subheader("Sınıf Olasılıkları")
        plot_probs(CLASS_NAMES, probs)

