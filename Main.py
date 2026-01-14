import cv2 as cv
import numpy as np
import pytesseract

# Change this path if Tesseract is installed elsewhere
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

vd = cv.VideoCapture(0)

lower = np.array([100, 75, 50])
upper = np.array([140, 255, 255])

kernel = np.ones((3,3), np.uint8)

MIN_AREA = 800
MAX_AREA = 20000

canvas = None
text_canvas = None
prev_point = None

draw_color = (255, 0, 0)

paused = False
drawing_mode = True
text_mode = False

MAX_JUMP_DISTANCE = 40

recognized_text = ""

while True:
    ret, frame = vd.read()
    if not ret:
        break

    frame = cv.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    if text_canvas is None:
        text_canvas = np.zeros_like(frame)

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, lower, upper)

    eroded = cv.erode(mask, kernel, iterations=1)
    opened = cv.dilate(eroded, kernel, iterations=1)

    contours, _ = cv.findContours(opened, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    pen_detected = False
    current_point = None

    if contours and not paused:
        largest_contour = max(contours, key=cv.contourArea)
        area = cv.contourArea(largest_contour)

        if MIN_AREA < area < MAX_AREA:
            pen_detected = True

            cv.drawContours(frame, [largest_contour], -1, (0,255,0), 2)

            current_point = tuple(
                largest_contour[largest_contour[:,:,1].argmin()][0]
            )

            cv.circle(frame, current_point, 6, (0,0,255), -1)

            if prev_point is not None:
                distance = np.linalg.norm(
                    np.array(current_point) - np.array(prev_point)
                )

                if distance < MAX_JUMP_DISTANCE:
                    if drawing_mode:
                        cv.line(canvas, prev_point, current_point, draw_color, 10)
                    if text_mode:
                        cv.line(text_canvas, prev_point, current_point, (255,255,255), 10)

            prev_point = current_point

    if not pen_detected:
        prev_point = None

    result = cv.add(frame, canvas)
    cv.imshow("Virtual Teaching Board", result)
    cv.imshow("Text Board", text_canvas)

    # Display recognized text
    text_display = np.zeros((200, 800, 3), dtype=np.uint8)
    cv.putText(text_display, recognized_text, (10,100),
               cv.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv.imshow("Recognized Text", text_display)

    key = cv.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('c'):
        canvas = np.zeros_like(frame)
        text_canvas = np.zeros_like(frame)
        recognized_text = ""

    elif key == ord('p'):
        paused = not paused

        # OCR is triggered ONLY when paused
        if paused and text_mode:
            gray = cv.cvtColor(text_canvas, cv.COLOR_BGR2GRAY)
            _, thresh = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

            recognized_text = pytesseract.image_to_string(
                thresh,
                config="--psm 6"
            )

    elif key == ord('d'):
        drawing_mode = True
        text_mode = False

    elif key == ord('t'):
        drawing_mode = False
        text_mode = True

    elif key == ord('b'):
        draw_color = (255, 0, 0)

    elif key == ord('g'):
        draw_color = (0, 255, 0)

    elif key == ord('r'):
        draw_color = (0, 0, 255)

vd.release()
cv.destroyAllWindows()
