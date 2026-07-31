import threading
import time
from datetime import datetime

import cv2
from ultralytics import YOLO

from imou_client import DEVICES, get_access_token, get_live_stream_url
from video_reader import LatestFrameReader, resize_max_width

PERSON_CLASS_ID = 0
ABSENCE_FRAMES_TO_CLEAR = 15
MAX_DISPLAY_WIDTH = 960


def watch_camera(device: dict, token: str) -> None:
    name = device["name"]
    url = get_live_stream_url(token, device["id"], device["channel"])
    reader = LatestFrameReader(url).start()
    if not reader.opened:
        print(f"[{name}] no se pudo abrir el stream")
        return

    model = YOLO("yolov8n.pt")
    present = False
    frames_without_person = 0

    while reader.opened:
        frame = reader.read()
        if frame is None:
            time.sleep(0.05)
            continue

        frame = resize_max_width(frame, MAX_DISPLAY_WIDTH)
        results = model(frame, classes=[PERSON_CLASS_ID], verbose=False)[0]
        found = len(results.boxes) > 0

        if found:
            frames_without_person = 0
            if not present:
                present = True
                print(f"[{name}] {datetime.now():%H:%M:%S} persona detectada")
        else:
            frames_without_person += 1
            if present and frames_without_person >= ABSENCE_FRAMES_TO_CLEAR:
                present = False
                print(f"[{name}] {datetime.now():%H:%M:%S} ya no hay persona")

        cv2.imshow(name, results.plot())
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if not reader.opened:
        print(f"[{name}] se perdio la senal")
    reader.stop()
    cv2.destroyWindow(name)


def main() -> None:
    token = get_access_token()
    threads = [
        threading.Thread(target=watch_camera, args=(device, token), daemon=True)
        for device in DEVICES
    ]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nCerrando...")


if __name__ == "__main__":
    main()
