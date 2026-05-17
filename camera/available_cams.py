"""Visual scanner for available cameras.

A small helper script that opens every camera index in turn and shows a frame
for ~1.5 seconds so you can identify which physical lens is at which index.
"""
import cv2

# Text overlay constants taken verbatim from
# /home/snorlix/camera_calibration/03_available_cams.py:6-18
font = cv2.FONT_HERSHEY_SIMPLEX
org = (00, 185)
fontScale = 1
color = (0, 0, 255)
thickness = 2


def check_cameras(max_cameras: int = 10):
    """Scan camera indices 0..max_cameras-1 and briefly display each feed.

    Function body taken from /home/snorlix/camera_calibration/03_available_cams.py:20-46
    Returns the list of camera indices that responded successfully.
    """
    cams_test = 0
    cams = []
    while cams_test < max_cameras:
        cap = cv2.VideoCapture(cams_test)
        test, frame = cap.read()
        if test is True:
            text = "The camera number is: " + str(cams_test)
            frame = cv2.putText(
                frame, text, org, font, fontScale, color, thickness, cv2.LINE_AA, False
            )
            name_camera = "Video cam num: " + str(cams_test)
            cv2.imshow(name_camera, frame)
            key = cv2.waitKey(1500)
            cams.append(cams_test)
            if key == 27:  # ESC to break early
                break
        print("Camera : " + str(cams_test) + " /// result: " + str(test))
        cap.release()
        cams_test += 1

    cv2.destroyAllWindows()
    return cams


if __name__ == "__main__":
    # Entry point pattern taken from
    # /home/snorlix/camera_calibration/03_available_cams.py:48-52
    c = check_cameras()
    print(c)
