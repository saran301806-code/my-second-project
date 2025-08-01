import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np

def load_model():
    print("🔄 Loading MobileNetV2 model...")
    model = MobileNetV2(weights='imagenet')
    print("✅ Model loaded successfully.")
    return model

def prepare_image(img_path):
    print(f"📷 Loading and preprocessing image: {img_path}")
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array

def predict_image(model, img_array):
    print("🔍 Making prediction...")
    preds = model.predict(img_array)
    decoded = decode_predictions(preds, top=1)[0][0]
    print(f"🎯 Prediction: {decoded[1]} ({decoded[2]*100:.2f}% confidence)")

if __name__ == "__main__":
    model = load_model()
    img_path = input("Enter the path to your image file: ")
    try:
        img_array = prepare_image(img_path)
        predict_image(model, img_array)
    except Exception as e:
        print(f"❌ Error: {e}")
