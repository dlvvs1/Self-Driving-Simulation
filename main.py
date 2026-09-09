import cv2
import numpy as np

def detect_lanes(frame):
    # Grayscale and blur
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    
    # Region of Interest (ROI) mask
    height, width = edges.shape
    mask = np.zeros_like(edges)
    polygon = np.array([[(0, height), (width, height), (width // 2, height // 2 + 50)]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    cropped_edges = cv2.bitwise_and(edges, mask)
    
    # Hough Line detection
    lines = cv2.HoughLinesP(cropped_edges, 1, np.pi/180, 50, minLineLength=40, maxLineGap=50)
    return lines, width

def make_decision(lines, width):
    if lines is None:
        return "WAITING...", (0, 0, 255)
        
    # Standardize array shape to (-1, 4) to prevent unpacking errors
    lines = np.reshape(lines, (-1, 4))
    
    line_x = []
    for x1, y1, x2, y2 in lines:
        line_x.extend([x1, x2])
        
    if not line_x:
        return "WAITING...", (0, 0, 255)
        
    avg_lane_center = np.mean(line_x)
    frame_center = width / 2
    threshold = 50
    
    if avg_lane_center < frame_center - threshold:
        return "STEER LEFT", (0, 255, 255)
    elif avg_lane_center > frame_center + threshold:
        return "STEER RIGHT", (0, 255, 255)
    else:
        return "GO STRAIGHT", (0, 255, 0)

sources = {
    '1': 'solidWhiteRight.mp4',
    '2': 'solidYellowLeft.mp4',
    '3': 'challenge.mp4',
    '0': 0  # Default Webcam
}

current_source = '1'
cap = cv2.VideoCapture(sources[current_source])

print("Controls: [1, 2, 3] for Videos | [0] for Webcam | [q] to Quit")

while True:
    ret, frame = cap.read()
    
    # Loop video back to beginning when finished
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
        if not ret:
            break

    lines, width = detect_lanes(frame)
    command, color = make_decision(lines, width)

    # Visual rendering: Draw blue lane segments
    if lines is not None:
        formatted_lines = np.reshape(lines, (-1, 4))
        for x1, y1, x2, y2 in formatted_lines:
            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 3)

    # Visual rendering: Navigation overlays
    cv2.putText(frame, f"Source: {sources[current_source]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"AI: {command}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.imshow("AI Self-Driving Simulation", frame)

    key = cv2.waitKey(25) & 0xFF
    if key == ord('q'):
        break
    elif chr(key) in sources:
        current_source = chr(key)
        cap.release()
        cap = cv2.VideoCapture(sources[current_source])
        print(f"Switched to: {sources[current_source]}")

cap.release()
cv2.destroyAllWindows()