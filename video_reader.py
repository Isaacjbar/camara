import threading

import cv2


class LatestFrameReader:
    """Continuously reads from the stream, always keeping only the newest frame.

    Decouples decode speed from processing speed so a slow model can't build up
    a growing backlog (which is what makes live HLS streams eventually stall).
    """

    def __init__(self, url: str):
        self.cap = cv2.VideoCapture(url)
        self.opened = self.cap.isOpened()
        self.frame = None
        self.running = True
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "LatestFrameReader":
        self._thread.start()
        return self

    def _loop(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.opened = False
                break
            with self._lock:
                self.frame = frame

    def read(self):
        with self._lock:
            return self.frame

    def stop(self) -> None:
        self.running = False
        self.cap.release()


def resize_max_width(frame, max_width: int):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, int(h * scale)))
