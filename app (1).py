import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# 1. Model load karein (Direct Local File se)
@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(model_path="rice_model.tflite")
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_model()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

CLASS_NAMES = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']

# App Title & Description
st.title("Rice Variety Classification 🌾")
st.write("Upload a rice image to classify its species:")

# 2. Input Field (Image Upload)
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

# 3. Prediction Logic
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Classify Rice"):
        # Image Preprocessing (150x150, Rescale 1./255)
        img = image.resize((150, 150))
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        interpreter.set_tensor(input_details[0]['index'], img_array)
        interpreter.invoke()
        prediction = interpreter.get_tensor(output_details[0]['index'])[0]

        predicted_class = CLASS_NAMES[np.argmax(prediction)]
        confidence = float(np.max(prediction)) * 100

        st.success(f"Predicted Species: **{predicted_class}**")
        st.write(f"Confidence Level: **{confidence:.2f}%**")

    # 4. Model Performance Info
    st.markdown("---")
    st.subheader("📊 Model Information")
    st.text("""
    Target Classes: Arborio, Basmati, Ipsala, Jasmine, Karacadag
    Architecture: Custom CNN
    Format: Optimized TensorFlow Lite
    """)
