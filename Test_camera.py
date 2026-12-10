import cv2

CAMERA_INDEX = 0

camera = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

if not camera.isOpened():
    print("ERROR: Cannot open camera.")
    raise SystemExit

print("Camera opened successfully.")
print("Press Q to quit.")

while True:

    success, frame = camera.read()

    if not success:
        print("ERROR: Cannot read frame.")
        break

    frame = cv2.flip

    cv2.imshow(
        "UGREEN Webcam Test",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
