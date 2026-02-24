import streamlit as st
import os
import shutil
from PIL import Image
from utils.dataset_manager import download_dataset
from utils.trainer import train_model
from utils.inference import run_live_inference

st.set_page_config(page_title="Face Mask Compliance Detection", layout="wide")

st.title("Face Mask Compliance Detection System")

# Sidebar for Navigation
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox("Choose the mode",
    ["Home", "Dataset Management", "Train Model", "Live Inference"])

# --- HOME PAGE ---
if app_mode == "Home":
    st.header("Welcome")
    st.write("""
    This application allows you to train and deploy a YOLOv8 model for Face Mask Compliance Detection.
    It covers the entire pipeline: from downloading a dataset to training a model and running live inference.
    """)

    st.image("https://raw.githubusercontent.com/ultralytics/assets/main/yolov8/banner-yolov8.png", use_container_width=True)

# --- DATASET MANAGEMENT PAGE ---
elif app_mode == "Dataset Management":
    st.header("Dataset Management")
    st.write("Download a dataset from Roboflow Universe to train your model.")

    with st.form("dataset_form"):
        api_key = st.text_input("Roboflow API Key", type="password", help="Get this from your Roboflow account settings.")
        workspace = st.text_input("Workspace", value="roboflow-universe-projects") # Example default
        project = st.text_input("Project", value="face-mask-detection-kph3z") # Example default
        version = st.number_input("Version", value=1, min_value=1)

        submit_button = st.form_submit_button("Download Dataset")

    if submit_button:
        if not api_key:
            st.error("Please enter your Roboflow API Key.")
        else:
            with st.spinner("Downloading dataset... this may take a while."):
                location = download_dataset(api_key, workspace, project, version)
                if location:
                    st.success(f"Dataset downloaded successfully to: {location}")
                    st.session_state['data_yaml'] = os.path.join(location, "data.yaml")
                else:
                    st.error("Failed to download dataset. Check your API key and project details.")

# --- TRAIN MODEL PAGE ---
elif app_mode == "Train Model":
    st.header("Train Model")
    st.write("Configure and train your YOLOv8 model.")

    col1, col2 = st.columns(2)

    with col1:
        model_size = st.selectbox("Model Size", ["n", "s", "m", "l", "x"], index=0,
                                  help="n=Nano (fastest), x=XLarge (most accurate)")
        epochs = st.number_input("Epochs", min_value=1, value=10, step=1)

    with col2:
        imgsz = st.number_input("Image Size", min_value=320, value=640, step=32)
        batch_size = st.number_input("Batch Size", min_value=1, value=16, step=1)

    # Check if data.yaml exists
    data_yaml = st.text_input("Path to data.yaml", value=st.session_state.get('data_yaml', ""))

    if st.button("Start Training"):
        if not data_yaml or not os.path.exists(data_yaml):
            st.error("Invalid data.yaml path. Please download a dataset first or provide a valid path.")
        else:
            st.info("Training started... Check your terminal for live logs.")
            with st.spinner("Training in progress..."):
                best_model_path = train_model(data_yaml, epochs, imgsz, batch_size, model_size)

            if best_model_path:
                st.success(f"Training complete! Model saved at: {best_model_path}")
                st.balloons()

                # Try to display results
                results_dir = os.path.dirname(os.path.dirname(best_model_path))
                confusion_matrix = os.path.join(results_dir, "confusion_matrix.png")
                results_png = os.path.join(results_dir, "results.png")

                if os.path.exists(confusion_matrix):
                    st.image(confusion_matrix, caption="Confusion Matrix")
                if os.path.exists(results_png):
                    st.image(results_png, caption="Training Results")
            else:
                st.error("Training failed.")

# --- LIVE INFERENCE PAGE ---
elif app_mode == "Live Inference":
    st.header("Live Inference")
    st.write("Run real-time detection on your webcam feed.")

    # Find available models
    runs_dir = "runs/detect"
    available_models = []
    if os.path.exists(runs_dir):
        for root, dirs, files in os.walk(runs_dir):
            if "best.pt" in files:
                available_models.append(os.path.join(root, "best.pt"))

    # Add default pretrained if no custom models found
    if not available_models:
        available_models.append("yolov8n.pt")

    model_path = st.selectbox("Select Model", available_models)
    conf_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)

    if st.button("Launch Live Feed"):
        st.info("Launching OpenCV window... Check your taskbar if it doesn't appear on top.")
        try:
            run_live_inference(model_path, conf_threshold)
        except Exception as e:
            st.error(f"Error launching inference: {e}")
