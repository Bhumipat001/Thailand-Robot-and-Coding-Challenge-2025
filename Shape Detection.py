import cv2
import os
import datetime

output_dir = "D:/AGVcam/CapturedImages"
os.makedirs(output_dir, exist_ok=True)

url = "http://192.168.0.10:81/stream"
cap = cv2.VideoCapture(url)

if not cap.isOpened():
    print("ไม่สามารถเชื่อมต่อกับ ESP32-CAM ได้")
    exit()

capture_done = False

def detect_shapes(frame):
    global capture_done
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:
            epsilon = 0.01 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            if len(approx) == 3:
                color = (0, 255, 0)
                cv2.drawContours(frame, [approx], 0, color, 4)
                cv2.putText(frame, "Triangle", tuple(approx[0][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                save_image(frame, "Triangle")
            elif len(approx) == 4:
                color = (255, 0, 0)
                cv2.drawContours(frame, [approx], 0, color, 4)
                cv2.putText(frame, "Rectangle", tuple(approx[0][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                save_image(frame, "Rectangle")
            elif len(approx) == 5:
                color = (255, 255, 0)
                cv2.drawContours(frame, [approx], 0, color, 4)
                cv2.putText(frame, "Pentagon", tuple(approx[0][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                save_image(frame, "Pentagon")
            elif len(approx) == 6:
                color = (0, 255, 255)
                cv2.drawContours(frame, [approx], 0, color, 4)
                cv2.putText(frame, "Hexagon", tuple(approx[0][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                save_image(frame, "Hexagon")
            elif len(approx) == 8:
                color = (255, 0, 255)
                cv2.drawContours(frame, [approx], 0, color, 4)
                cv2.putText(frame, "Octagon", tuple(approx[0][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                save_image(frame, "Octagon")

def save_image(frame, shape_name):
    shape_dir = os.path.join(output_dir, shape_name)
    os.makedirs(shape_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{shape_name}_{timestamp}.jpg"
    filepath = os.path.join(shape_dir, filename)
    cv2.imwrite(filepath, frame)
    print(f"Saved: {filepath}")

while True:
    ret, frame = cap.read()
    if not ret:
        print("ไม่สามารถอ่านเฟรมได้")
        break
    frame = cv2.flip(frame, 0)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)
    detect_shapes(frame)
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    combined_frame = cv2.hconcat([frame, edges_colored])
    cv2.imshow("Shape Detection", combined_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()