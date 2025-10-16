import streamlit as st
import cv2
import numpy as np
from mtcnn import MTCNN
from PIL import Image

st.title("🟢 Face Detection App")

# Instructions
st.markdown("""
### Instructions:
1. Upload one or more images with faces.
2. Click 'Detect Faces' to highlight faces and facial landmarks.
3. Download the processed images with rectangles and keypoints.
""")

# Upload image(s)
uploaded_files = st.file_uploader("Choose image(s)...", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

# Initialize detector
detector = MTCNN()

if uploaded_files:
    for uploaded_file in uploaded_files:
        # Convert uploaded file to OpenCV image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Detect faces
        faces = detector.detect_faces(img_rgb)
        st.write(f"Detected {len(faces)} face(s) in {uploaded_file.name}")

        # Draw rectangles and keypoints
        for face in faces:
            x, y, w, h = face['box']
            cv2.rectangle(img_rgb, (x, y), (x + w, y + h), (0, 255, 0), 2)
            for key, point in face['keypoints'].items():
                cv2.circle(img_rgb, point, 2, (255, 0, 0), 2)

        # Display image
        st.image(img_rgb, caption=f"Processed: {uploaded_file.name}", use_column_width=True)

        # Save & download image
        output_name = f"processed_{uploaded_file.name}"
        cv2.imwrite(output_name, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        with open(output_name, "rb") as f:
            st.download_button(
                label="Download Processed Image",
                data=f,
                file_name=output_name,
                mime="image/png"
            )
