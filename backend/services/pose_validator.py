import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import cv2
import os
import shutil
import urllib.request

# The address in Google's documentation, then an older official one as a backup
MODEL_URLS = [
    "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite/resolve/main/pose_landmarker_lite.task",
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
]

# Movement this uneven scores 0.5: steps that vary by 2% of the frame size.
# Chosen by hand, not measured on labelled videos.
HALF_SCORE_JERKINESS = 0.02

pose_landmarker = None

def _download_model(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Download to a temporary name, so a failed download isn't used next time
    partial_path = path + ".tmp"
    for url in MODEL_URLS:
        try:
            print(f"Downloading the pose model from {url}")
            with urllib.request.urlopen(url, timeout=30) as response, open(partial_path, "wb") as f:
                shutil.copyfileobj(response, f)
            os.replace(partial_path, path)
            return
        except OSError as e:
            print(f"Download failed: {e}")
    raise FileNotFoundError("Could not download the pose model")


def _initialize_pose_landmarker():
    """Lazily initialize the pose landmarker when first needed."""
    global pose_landmarker
    
    if pose_landmarker is not None:
        return
    
    try:
        MODEL_PATH = os.path.join(os.path.dirname(__file__), "../../models/pose_landmarker_lite.task")

        # If model doesn't exist, download it
        if not os.path.exists(MODEL_PATH):
            _download_model(MODEL_PATH)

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
    
    positions = []  # x and y of each body point, as fractions of the frame size
    visible = []    # which of those points are actually in view

    # Process every 5th frame for efficiency
    for frame in frames[::5]:
        try:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = pose_landmarker.detect(mp_image)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                positions.append(np.array([(lm.x, lm.y) for lm in landmarks]))
                visible.append(np.array([lm.visibility > 0.5 for lm in landmarks]))
        except Exception as e:
            print(f"Error detecting pose in frame: {e}")
            continue

    # How far the body moved between one sampled frame and the next. The model also
    # guesses points that are out of view, and those jump around, so skip them.
    steps = []
    for i in range(1, len(positions)):
        in_view = visible[i - 1] & visible[i]
        if in_view.any():
            steps.append(np.median(positions[i][in_view] - positions[i - 1][in_view], axis=0))

    # Jerkiness compares steps, so at least two are needed
    if len(steps) < 2:
        return None

    # Steady movement has similar steps, so the spread between them shows how
    # jerky the movement is
    jerkiness = np.sqrt(np.var(steps, axis=0).sum())
    return float(1 / (1 + (jerkiness / HALF_SCORE_JERKINESS) ** 2))
