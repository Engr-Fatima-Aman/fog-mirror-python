import ctypes
import time
import cv2
from camera import Camera

ctypes.windll.user32.SetProcessDPIAware()
SW = ctypes.windll.user32.GetSystemMetrics(0)
SH = ctypes.windll.user32.GetSystemMetrics(1)
WINDOW = "Fog Mirror"


def cover(img, w, h):
    """Fill the screen without stretching (crops the overflow)."""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    nw, nh = int(iw * s) + 1, int(ih * s) + 1
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x, y = (nw - w) // 2, (nh - h) // 2
    return r[y:y + h, x:x + w]


def main():
    cam = Camera()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    show_fps, fps, n, t0 = False, 0, 0, time.time()
    try:
        while True:
            frame = cam.read()
            if frame is None:
                cv2.waitKey(10)
                continue
            frame = cover(cv2.flip(frame, 1), SW, SH)  # flip = mirror
            n += 1
            if time.time() - t0 >= 1:
                fps, n, t0 = n, 0, time.time()
            if show_fps:
                cv2.putText(frame, f"{fps} FPS", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow(WINDOW, frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord("d"):
                show_fps = not show_fps
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()