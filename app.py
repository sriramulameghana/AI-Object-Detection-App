import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2

# Page configuration
st.set_page_config(
    page_title="AI Object Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 AI Object Detection App")
st.write("Detect objects using AI from images or webcam!")

# Load YOLO model
@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

model = load_model()

# Choose detection method
choice = st.radio(
    "Choose Detection Method",
    ["Upload Image", "Webcam"]
)

image = None

if choice == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

elif choice == "Webcam":
    camera_image = st.camera_input(
        "Take a picture using your webcam"
    )

    if camera_image is not None:
        image = Image.open(camera_image).convert("RGB")

# Confidence slider
confidence = st.slider(
    "Detection Confidence",
    0.1, 1.0, 0.5, 0.1
)

# Object detection
if image is not None:

    st.subheader("Original Image")
    st.image(image, use_container_width=True)

    if st.button("Detect Objects"):

        with st.spinner("Detecting objects..."):

            results = model.predict(
                source=image,
                conf=confidence
            )

            output = results[0].plot()
            output = cv2.cvtColor(
                output, cv2.COLOR_BGR2RGB
            )

        st.subheader("Detection Results")
        st.image(output, use_container_width=True)

        st.success("Detection completed!")

        # Detection statistics
        st.subheader("Detection Statistics")

        boxes = results[0].boxes

        if len(boxes) == 0:
            st.warning("No objects detected.")

        else:
            detected_objects = []
            object_counts = {}

            for box in boxes:
                class_id = int(box.cls[0])
                score = float(box.conf[0])
                name = model.names[class_id]

                detected_objects.append({
                    "Object": name,
                    "Confidence": f"{score * 100:.2f}%"
                })

                object_counts[name] = (
                    object_counts.get(name, 0) + 1
                )

            col1, col2 = st.columns(2)

            col1.metric(
                "Total Objects",
                len(detected_objects)
            )

            col2.metric(
                "Unique Categories",
                len(object_counts)
            )

            st.subheader("Object Counts")

            for name, count in object_counts.items():
                st.write(f"{name}: {count}")

            st.subheader("Detection Details")

            for item in detected_objects:
             st.write(
                f"**Object:** {item['Object']} | "
                f"**Confidence:** {item['Confidence']}"
            )

else:
    st.info("Please upload an image or capture a webcam photo.")