import streamlit as st
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image

# Initialize Streamlit Page
st.set_page_config(page_title="VisionAid Prototype", layout="wide")
st.title("👁️ VisionAid - Web Prototype")
st.write("Take a picture or upload an image to test the YOLOv8 + MiDaS depth estimation pipeline.")

# --- Load Models (Cached for performance) ---
@st.cache_resource
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load YOLOv8
    yolo = YOLO("yolov8n.pt") 
    
    # Load MiDaS
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    midas.to(device)
    midas.eval()
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform
    
    return device, yolo, midas, transform

device, yolo_model, midas, transform = load_models()

# Priority mapping
priority_dict = {
  "person": "high", "car": "high", "truck": "high", "bus": "high",
  "motorcycle": "high", "bicycle": "high", "stairs": "high",
  "chair": "medium", "table": "medium", "door": "medium",
  "couch": "medium", "bed": "medium", "toilet": "medium",
  "bottle": "low", "phone": "low", "book": "low",
  "cup": "low", "laptop": "low", "keyboard": "low"
}

# --- UI for Input ---
img_file_buffer = st.camera_input("Take a picture")
uploaded_file = st.file_uploader("Or upload an image", type=["jpg", "jpeg", "png"])

input_image = None
if img_file_buffer is not None:
    input_image = Image.open(img_file_buffer)
elif uploaded_file is not None:
    input_image = Image.open(uploaded_file)

if input_image is not None:
    # Convert PIL Image to OpenCV format (BGR)
    cv_img = cv2.cvtColor(np.array(input_image), cv2.COLOR_RGB2BGR)
    
    st.subheader("Analysis Results:")
    col1, col2 = st.columns([2, 1])
    
    with st.spinner('Analyzing Frame...'):
        # 1. Night Mode Detection
        gray_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray_img)
        night_mode = False
        
        if brightness < 80:
            night_mode = True
            lab = cv2.cvtColor(cv_img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl,a,b))
            cv_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
            
        # 2. Object Detection
        results = yolo_model(cv_img, conf=0.5)[0]
        
        # 3. Depth Estimation
        img_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        input_batch = transform(img_rgb).to(device)
        
        with torch.no_grad():
            prediction = midas(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img_rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        
        depth_map = prediction.cpu().numpy()
        
        # Process Bounding Boxes
        detected_objects = []
        annotated_img = img_rgb.copy()
        
        for box in results.boxes:
            cls_id = int(box.cls[0].item())
            label = yolo_model.names[cls_id]
            
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            
            # Depth Median
            roi_depth = depth_map[y1:y2, x1:x2]
            median_depth = np.median(roi_depth) if roi_depth.size > 0 else 0
            
            # Determine Distance Category
            distance = "far"
            if median_depth > 2000:
                distance = "very close"
            elif median_depth > 1200:
                distance = "close"
            elif median_depth > 500:
                distance = "nearby"
                
            priority = priority_dict.get(label, "low")
            
            detected_objects.append({
                "label": label,
                "priority": priority,
                "distance": distance,
                "depth_score": float(median_depth),
                "bbox": [x1, y1, x2, y2]
            })
            
            # Draw on image
            color = (255, 0, 0) # Red for box
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_img, f"{label} ({distance})", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
        # 4. Filter & Sort
        priority_map = {"high": 3, "medium": 2, "low": 1}
        detected_objects.sort(key=lambda x: (priority_map.get(x["priority"], 0), x["depth_score"]), reverse=True)
        top_objects = detected_objects[:3]

    # Render Output
    with col1:
        st.image(annotated_img, caption="Detected Objects", use_column_width=True)
    
    with col2:
        st.write(f"**Brightness Score:** {brightness:.1f}/255.0")
        st.write(f"**Night Mode Applied:** {'Yes' if night_mode else 'No'}")
        
        st.markdown("### Top Objects for Audio Announcement:")
        if not top_objects:
            st.success("No apparent obstacles.")
        for idx, obj in enumerate(top_objects):
            st.info(f"**{idx + 1}. {obj['label'].capitalize()}**\n\nDistance: {obj['distance']}\n\nPriority: {obj['priority']}")
