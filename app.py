import datetime
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf

# Page Configuration
st.set_page_config(
    page_title="KI-Fundbüro Dashboard", page_icon="🔍", layout="wide"
)

# Constants & Class Mapping
MODEL_PATH = "keras_model.h5"
CLASS_MAPPING = {
    0: {
        "label": "Oberbekleidung (Jacken, Pullover, T-Shirts)",
        "storage": "Kiste A (Schrank)",
        "icon": "🧥",
    },
    1: {
        "label": "Accessoires (Mützen, Taschen, Schals)",
        "storage": "Kiste B (Regal)",
        "icon": "🎒",
    },
}


# Model Loader with Caching
@st.cache_resource
def load_keras_model(path: str):
    try:
        model = tf.keras.models.load_model(path, compile=False)
        return model
    except Exception as e:
        st.error(
            f"Modell konnte nicht geladen werden. Stelle sicher, dass '{path}' existiert. Fehler: {e}"
        )
        return None


# Preprocessing Pipeline
def preprocess_image(image: Image.Image) -> np.ndarray:
    # Resize image to match model input dimensions (224x224)
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    image_array = np.asarray(image)

    # Convert to RGB if grayscale or RGBA
    if image_array.ndim == 2:
        image_array = np.stack((image_array,) * 3, axis=-1)
    elif image_array.shape[2] == 4:
        image_array = image_array[:, :, :3]

    # Normalize image to [-1, 1] range (MobileNet Standard)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1.0

    # Expand dimensions for batch size: (1, 224, 224, 3)
    data = np.expand_dims(normalized_image_array, axis=0)
    return data


# Session State Initialization
if "inventory" not in st.session_state:
    st.session_state.inventory = pd.DataFrame(
        columns=[
            "ID",
            "Kategorie",
            "Lagerort",
            "Fundort",
            "Funddatum",
            "Anmerkungen",
            "Erfasst am",
        ]
    )

# UI Header
st.title("🔍 Intelligentes Digitales Fundbüro")
st.markdown(
    "Automatisierte Fundstück-Erfassung & Klassifizierung via Computer Vision"
)
st.divider()

# Layout Columns
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("📸 Fundstück erfassen")
    uploaded_file = st.file_uploader(
        "Lade ein Foto des Fundstücks hoch", type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Hochgeladenes Bild", use_column_width=True)

        model = load_keras_model(MODEL_PATH)

        if model is not None:
            # Inference Pipeline
            processed_img = preprocess_image(image)
            predictions = model.predict(processed_img)[0]

            predicted_class = int(np.argmax(predictions))
            confidence = float(predictions[predicted_class])

            class_info = CLASS_MAPPING.get(
                predicted_class, CLASS_MAPPING[0]
            )

            # Results Section
            st.markdown("### 🤖 KI-Analyse")
            st.success(
                f"**Erkannte Kategorie:** {class_info['icon']} {class_info['label']}"
            )
            st.info(f"**Empfohlener Lagerort:** {class_info['storage']}")

            st.write("**Wahrscheinlichkeiten:**")
            st.write(f"🧥 Oberbekleidung: {predictions[0] * 100:.1f}%")
            st.progress(float(predictions[0]))
            st.write(f"🎒 Accessoires: {predictions[1] * 100:.1f}%")
            st.progress(float(predictions[1]))

            # Registration Form
            st.divider()
            st.subheader("📝 Im System registrieren")
            with st.form("registration_form"):
                fundort = st.text_input(
                    "Fundort", placeholder="z.B. Mensa, Raum 102"
                )
                funddatum = st.date_input("Funddatum", datetime.date.today())
                anmerkungen = st.text_area(
                    "Zusatzanmerkungen",
                    placeholder="Farbe, Zustand, Marke...",
                )

                submit_button = st.form_submit_button("Fundstück speichern")

                if submit_button:
                    new_id = len(st.session_state.inventory) + 1
                    new_entry = {
                        "ID": f"ITEM-{new_id:03d}",
                        "Kategorie": class_info["label"],
                        "Lagerort": class_info["storage"],
                        "Fundort": fundort if fundort else "Unbekannt",
                        "Funddatum": str(funddatum),
                        "Anmerkungen": anmerkungen if anmerkungen else "-",
                        "Erfasst am": datetime.datetime.now().strftime(
                            "%Y-%m-%d %H:%M"
                        ),
                    }
                    st.session_state.inventory = pd.concat(
                        [
                            st.session_state.inventory,
                            pd.DataFrame([new_entry]),
                        ],
                        ignore_index=True,
                    )
                    st.toast("Fundstück erfolgreich registriert!", icon="✅")

with col_right:
    st.subheader("📊 Inventar-Dashboard")

    if st.session_state.inventory.empty:
        st.info("Noch keine Fundstücke registriert.")
    else:
        st.dataframe(
            st.session_state.inventory, use_container_width=True, hide_index=True
        )

        # CSV Export Option
        csv_data = st.session_state.inventory.to_csv(index=False).encode(
            "utf-8"
        )
        st.download_button(
            label="📥 Inventar als CSV exportieren",
            data=csv_data,
            file_name="fundbuero_inventar.csv",
            mime="text/csv",
        )