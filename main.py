import cv2
import numpy as np

# --- SAME PROCESSING FUNCTIONS FROM BEFORE ---
def detect_lanes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    
    height, width = edges.shape
    mask = np.zeros_like(edges)
    polygon = np.array([[(0, height), (width, height), (width // 2, height // 2 + 50)]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    cropped_edges = cv2.bitwise_and(edges, mask)
    
    lines = cv2.HoughLinesP(cropped_edges, 1, np.pi/180, 50, maxLineGap=50)
    return lines, width

def make_decision(lines, width):
    if lines is None: return "WAITING...", (0, 0, 255)
    line_x = [x for line in lines for x1, y1, x2, y2 in line for x in (x1, x2)]
    avg_lane_center = np.mean(line_x)
    frame_center = width / 2
    threshold = 50
    
    if avg_lane_center < frame_center - threshold: return "STEER LEFT", (0, 255, 255)
    elif avg_lane_center > frame_center + threshold: return "STEER RIGHT", (0, 255, 255)
    else: return "GO STRAIGHT", (0, 255, 0)

# --- NEW MULTI-SOURCE LOGIC ---

sources = {
    '1': 'solidWhiteRight.mp4',
    '2': 'solidYellowLeft.mp4',
    '3': 'challenge.mp4',
    '0': 0  # Webcam
}

current_source = '1'
cap = cv2.VideoCapture(sources[current_source])

print("Controls: [1, 2, 3] for Videos | [0] for Webcam | [q] to Quit")

while True:
    ret, frame = cap.read()
    
    # If video ends, restart it automatically
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    # Process and Display
    lines, width = detect_lanes(frame)
    command, color = make_decision(lines, width)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 3)

    cv2.putText(frame, f"Source: {sources[current_source]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"AI: {command}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.imshow("AI Self-Driving Simulation", frame)

    # Keyboard Input Handling
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif chr(key) in sources:
        current_source = chr(key)
        cap.release()
        cap = cv2.VideoCapture(sources[current_source])
        print(f"Switched to: {sources[current_source]}")

cap.release()
cv2.destroyAllWindows()