import cv2
import numpy as np
from config import FG_THRESHOLD, HEATMAP_BLUR_SIZE

def process_frame(frame, gray_bg_model, kernel):
    #Get total pixels
    total_pixels = frame.shape[0] * frame.shape[1]
    #Foreground extraction
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_delta = cv2.absdiff(gray_frame, gray_bg_model)
    _, fg_mask = cv2.threshold(frame_delta, FG_THRESHOLD, 255, cv2.THRESH_BINARY)

    #Noise removal
    clean_mask = cv2.erode(fg_mask, kernel, iterations=1)
    clean_mask = cv2.dilate(clean_mask, kernel, iterations=2)

    #Occupancy calculation
    white_pixels = np.sum(clean_mask == 255)
    occupancy = (white_pixels / total_pixels) * 100
    
    #Heatmap generation
    blur_mask = cv2.GaussianBlur(clean_mask, HEATMAP_BLUR_SIZE, 0)
    heatmap = cv2.applyColorMap(blur_mask, cv2.COLORMAP_JET)

    return occupancy, clean_mask, heatmap
