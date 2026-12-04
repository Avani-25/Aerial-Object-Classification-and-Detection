import os
import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
mobilenet_pre = tf.keras.applications.mobilenet_v2.preprocess_input
resnet_pre = tf.keras.applications.resnet50.preprocess_input
effnet_pre = tf.keras.applications.efficientnet.preprocess_input
                              
st.set_page_config(page_title="Aerial Object Classifier", page_icon="🛰️", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INFO_PATH = os.path.join(BASE_DIR, "models", "best_model_info.json")
YOLO_PATH = os.path.join(BASE_DIR, "models", "yolov8_best.pt")

# Must match the preprocessing used when the model was trained
PREPROCESSORS = {
    "rescale_0_1": lambda x: x / 255.0,
    "mobilenet_v2": mobilenet_pre,
    "resnet50": resnet_pre,
    "efficientnet": effnet_pre,
}


@st.cache_resource
def load_classifier():
    with open(INFO_PATH) as f:
        info = json.load(f)
    model = tf.keras.models.load_model(os.path.join(BASE_DIR, info["model_path"]))
    return model, info


@st.cache_resource
def load_yolo():
    if not os.path.exists(YOLO_PATH):
        return None
    from ultralytics import YOLO
    return YOLO(YOLO_PATH)


def classify(image, model, info):
    size = tuple(info["img_size"])
    img = image.convert("RGB").resize(size, Image.NEAREST)   # same as Keras training loader
    arr = np.array(img, dtype=np.float32)
    arr = PREPROCESSORS[info["preprocessing"]](arr)
    arr = np.expand_dims(arr, axis=0)

    p_drone = float(model.predict(arr, verbose=0)[0][0])      # sigmoid output = P(drone)
    label = "Drone" if p_drone >= 0.5 else "Bird"
    confidence = p_drone if p_drone >= 0.5 else 1 - p_drone
    return label, confidence, p_drone


def detect(image, yolo, conf_threshold):
    result = yolo.predict(source=image.convert("RGB"), conf=conf_threshold,
                          imgsz=416, verbose=False)[0]
    plotted = result.plot()[:, :, ::-1]                       # BGR -> RGB
    detections = [(result.names[int(c)], float(s))
                  for c, s in zip(result.boxes.cls, result.boxes.conf)]
    return plotted, detections


# ---------------- UI ----------------
st.title("🛰️ Aerial Object Classification & Detection")
st.write("Upload an aerial image to find out whether it shows a **Bird** or a **Drone**.")

if not os.path.exists(INFO_PATH):
    st.error("models/best_model_info.json not found. Run notebook 05 (Cell 7) first.")
    st.stop()

classifier, info = load_classifier()
yolo_model = load_yolo()

with st.sidebar:
    st.header("⚙️ Settings")
    modes = ["Classification"]
    if yolo_model is not None:
        modes += ["Detection (YOLOv8)", "Both"]
    mode = st.radio("Mode", modes)

    conf_threshold = 0.25
    if yolo_model is not None:
        conf_threshold = st.slider("YOLO confidence threshold", 0.05, 0.95, 0.25, 0.05)
    else:
        st.info("YOLOv8 weights not found (models/yolov8_best.pt). Detection mode is disabled.")

    st.markdown("---")
    st.subheader("Model info")
    st.write(f"**Classifier:** {info['model_name']}")
    st.write(f"**Test accuracy:** {info['test_accuracy'] * 100:.2f}%")
    st.write(f"**Test F1:** {info['f1']:.4f}")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("👆 Upload a .jpg or .png image to start.")
    st.stop()

image = Image.open(uploaded)
left, right = st.columns(2)

with left:
    st.subheader("Uploaded image")
    st.image(image, use_container_width=True)

with right:
    if mode in ("Classification", "Both"):
        st.subheader("Classification result")
        with st.spinner("Classifying..."):
            label, conf, p_drone = classify(image, classifier, info)
        if label == "Drone":
            st.error(f"🚁 Prediction: **{label}**")
        else:
            st.success(f"🐦 Prediction: **{label}**")
        st.metric("Confidence", f"{conf * 100:.2f}%")
        st.progress(float(conf))
        st.caption(f"P(Bird) = {1 - p_drone:.4f}  |  P(Drone) = {p_drone:.4f}")

    if mode in ("Detection (YOLOv8)", "Both"):
        st.subheader("YOLOv8 detection")
        with st.spinner("Detecting..."):
            plotted, detections = detect(image, yolo_model, conf_threshold)
        st.image(plotted, use_container_width=True)
        if detections:
            for name, score in detections:
                st.write(f"• **{name}**: {score * 100:.1f}%")
        else:
            st.warning("No objects detected at this confidence threshold. Try lowering it.")


            