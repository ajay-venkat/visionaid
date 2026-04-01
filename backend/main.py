import base64
import io
import cv2
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, Form
from pydantic import BaseModel
from ultralytics import YOLO
import sys
import os

app = FastAPI()

# Configuration and Initialization
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load YOLOv8
yolo_model = YOLO("yolov8n.pt") 

# 2. Load MiDaSupdate all
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.to(device)
midas.eval()
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform

# Priorities
priority_dict = {
  "person": "high", "car": "high", "truck": "high", "bus": "high",
  "motorcycle": "high", "bicycle": "high", "stairs": "high",
  "chair": "medium", "table": "medium", "door": "medium",
  "couch": "medium", "bed": "medium", "toilet": "medium",
  "bottle": "low", "phone": "low", "book": "low",
  "cup": "low", "laptop": "low", "keyboard": "low"
}

class FrameData(BaseModel):
    image: str

@app.post("/analyze-frame")
async def analyze_frame(frame: FrameData):
    # Decode image
    try:
        image_bytes = base64.b64decode(frame.image)
        img_array = np.frombuffer(image_bytes, dtype=np.uint8)
        cv_img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if cv_img is None:
            return {"error": "Failed to decode image. Invalid image format."}
    except Exception as e:
        return {"error": f"Invalid base64 encoding: {str(e)}"}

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
    
    # Process BBoxes
    detected_objects = []
    
    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        label = yolo_model.names[cls_id]
        
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        
        # Depth Median
        roi_depth = depth_map[y1:y2, x1:x2]
        median_depth = np.median(roi_depth) if roi_depth.size > 0 else 0
        
        # Determine Distance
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
        
    # 4. Filter & Sort
    priority_map = {"high": 3, "medium": 2, "low": 1}
    detected_objects.sort(key=lambda x: (priority_map.get(x["priority"], 0), x["depth_score"]), reverse=True)
    
    return {
        "objects": detected_objects[:3],
        "night_mode_applied": night_mode,
        "frame_brightness": float(brightness)
    }

# Remaining endpoints stubs: /describe-scene, /voice-command, /emergency-alert
@app.post("/describe-scene")
async def describe_scene(frame: FrameData):
    return {"description": "Scene description goes here (Integrate GPT-4o Vision API)."}

@app.post("/voice-command")
async def voice_command(file: UploadFile):
    return {"command": "describe", "transcription": "what do you see", "action": "trigger_scene_description"}

class EmergencyData(BaseModel):
    latitude: float
    longitude: float
    user_name: str
    contacts: list

@app.post("/emergency-alert")
async def emergency_alert(data: EmergencyData):
    return {"status": "sent", "recipients": len(data.contacts), "message": "Emergency alert dispatched"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
