from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolo11n.pt")

# Read input image
image = cv2.imread("test image.jpeg")

if image is None:
    print("Error: Image not found!")
else:
    # Detect objects
    results = model(image)

    # Draw bounding boxes
    output = results[0].plot()

    # Save detected image
    cv2.imwrite("output.jpg", output)

    print("Object detection completed!")
    print("Detected objects:")

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        name = model.names[class_id]

        print(name, "-", round(confidence * 100, 2), "%")