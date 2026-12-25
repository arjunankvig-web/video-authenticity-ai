import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import cv2
import os
import shutil
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

pose_landmarker = None

def _initialize_pose_landmarker():
    """Lazily initialize the pose landmarker when first needed."""
    global pose_landmarker
    
    if pose_landmarker is not None:
        return
    
    try:
        MODEL_PATH = os.path.join(os.path.dirname(__file__), "../../models/pose_landmarker_lite.task")

        # If model doesn't exist, download it
        if not os.path.exists(MODEL_PATH):
            print("Downloading MediaPipe Pose Landmarker model...")
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            # Download to a temporary name so a failed download isn't reused
            partial_path = MODEL_PATH + ".tmp"
            with urllib.request.urlopen(MODEL_URL, timeout=30) as response, open(partial_path, "wb") as f:
                shutil.copyfileobj(response, f)
            os.replace(partial_path, MODEL_PATH)

        # Initialize pose landmarker
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False
        )
        pose_landmarker = vision.PoseLandmarker.create_from_options(options)
        print("Pose landmarker initialized successfully")
        
    except Exception as e:
        print(f"Error initializing pose landmarker: {e}")
        raise


def validate_pose(frames):
    """
    Validates pose smoothness across frames.
    Returns a score between 0 and 1 where 1 is perfect pose smoothness, or
    None if the model is unavailable or no person could be tracked.
    """
    try:
        _initialize_pose_landmarker()
    except Exception:
        # skip pose validation rather than fail the whole analysis
        print("Warning: pose landmarker unavailable, skipping pose validation")
        return None
    
    movement = []
    
    # Process every 5th frame for efficiency
    for frame in frames[::5]:
        try:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Create MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            
            # Detect pose
            result = pose_landmarker.detect(mp_image)
            
            if result.pose_landmarks:
                # Extract x, y coordinates from all landmarks
                coords = []
                for lm in result.pose_landmarks[0]:
                    coords.append([lm.x, lm.y])
                
                coords = np.array(coords)
                # Calculate mean position of all landmarks
                movement.append(np.mean(coords))
        except Exception as e:
            print(f"Error detecting pose in frame: {e}")
            continue
    
    # Two positions give one movement, and smoothness compares movements
    if len(movement) < 3:
        return None
    
    # Calculate smoothness using variance of movement differences
    smoothness = np.var(np.diff(movement))
    
    # Convert to score (lower smoothness variance = higher score)
    score = 1 / (1 + smoothness)
    
    return float(score)