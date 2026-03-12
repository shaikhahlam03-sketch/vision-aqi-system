import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Vision AQI System", layout="wide")

st.title("🌫 Vision-Based AQI Smoke Detection System")

st.write("Upload an image or capture a live photo to detect smoke pollution.")

# Upload image
uploaded_file = st.file_uploader("Upload Environment Image", type=["jpg","png","jpeg"])

# Camera capture
camera_photo = st.camera_input("Capture Live Photo")

image = None

if uploaded_file:
    image = Image.open(uploaded_file)

elif camera_photo:
    image = Image.open(camera_photo)

if image is not None:

    img = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(img, use_column_width=True)

    # Convert color spaces
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Smoke is gray/white so low saturation
    lower_smoke = np.array([0,0,120])
    upper_smoke = np.array([180,60,255])

    color_mask = cv2.inRange(hsv, lower_smoke, upper_smoke)

    # Texture detection (smoke is smooth)
    blur = cv2.GaussianBlur(gray,(25,25),0)

    # Edge detection
    edges = cv2.Canny(gray,50,150)

    edge_inverse = cv2.bitwise_not(edges)

    # Combine masks
    smoke_mask = cv2.bitwise_and(color_mask, edge_inverse)

    # Remove noise
    kernel = np.ones((5,5),np.uint8)
    smoke_mask = cv2.morphologyEx(smoke_mask, cv2.MORPH_OPEN, kernel)

    # Smoke percentage
    smoke_pixels = np.sum(smoke_mask==255)
    total_pixels = smoke_mask.size
    smoke_percentage = (smoke_pixels/total_pixels)*100

    # AQI prediction logic
    if smoke_percentage < 5:
        aqi = 40
        status = "Good"
    elif smoke_percentage < 15:
        aqi = 90
        status = "Moderate"
    elif smoke_percentage < 30:
        aqi = 140
        status = "Unhealthy"
    else:
        aqi = 220
        status = "Hazardous"

    # Confidence score
    confidence = min(95, smoke_percentage*3)

    with col2:
        st.subheader("Detected Smoke Regions")
        st.image(smoke_mask, use_column_width=True)

    # Heatmap overlay
    heatmap = cv2.applyColorMap(smoke_mask, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img,0.7,heatmap,0.3,0)

    st.subheader("Pollution Heatmap")
    st.image(overlay, use_column_width=True)

    # Dashboard
    st.subheader("AQI Prediction")

    col3, col4, col5 = st.columns(3)

    col3.metric("Smoke Level", f"{smoke_percentage:.2f}%")
    col4.metric("AQI Value", aqi)
    col5.metric("Confidence", f"{confidence:.1f}%")

    st.write("Air Quality Status:", status)

    # Health advice
    st.subheader("Health Advice")

    if aqi <= 50:
        st.success("Air quality is good. Outdoor activities are safe.")
    elif aqi <= 100:
        st.info("Moderate pollution. Sensitive groups should limit exposure.")
    elif aqi <= 150:
        st.warning("Unhealthy air. Reduce outdoor activities.")
    else:
        st.error("Hazardous air! Stay indoors and wear a mask.")

else:
    st.info("Upload or capture an image to start smoke detection.")