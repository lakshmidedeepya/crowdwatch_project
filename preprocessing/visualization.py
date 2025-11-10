import cv2

def draw_hud(frame, occupancy, status, color):
    # Draw Heads-Up Display (HUD) on the frame --colored border and status text
    cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), color, 10)
    # Draw semi-transparent background for text
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
    # Draw status text
    text = f"STATUS: {status} | OCCUPANCY: {occupancy:.2f}%"
    cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return frame
