import cv2
import numpy as np

def create_background_model(bg_image_paths):
    print(f"Building background model from {len(bg_image_paths)} frames..")
    frames_buffer = [cv2.imread(p) for p in bg_image_paths if cv2.imread(p) is not None]

    if not frames_buffer:
        print("Error: Could not read frames for background")
        return None

    median_frame = np.median(frames_buffer, axis=0).astype(np.uint8)
    gray_bg_model = cv2.cvtColor(median_frame, cv2.COLOR_BGR2GRAY)
    print("Background model built successfully")
    return gray_bg_model
