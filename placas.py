import threading
import time
from datetime import datetime

import cv2
from fast_alpr import ALPR

from imou_client import DEVICES, get_access_token, get_live_stream_url
from video_reader import LatestFrameReader, resize_max_width

MAX_DISPLAY_WIDTH = 960
CHECK_EVERY_N_FRAMES = 5  # el modelo de placas pesa mas, no hace falta correrlo cada frame
DEDUPE_SECONDS = 5  # no volver a loggear la misma placa si la vimos hace menos de esto

# Placas a vigilar (ejemplo - reemplaza con la lista real, ej. cargada de tu backend).
BLACKLIST = {
    "ABC1234",
    "XYZ9876",
}


def watch_camera(device: dict, token: str) -> None:
    name = device["name"]
    url = get_live_stream_url(token, device["id"], device["channel"])
    reader = LatestFrameReader(url).start()
    if not reader.opened:
        print(f"[{name}] no se pudo abrir el stream")
        return

    alpr = ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-xs-v2-global-model",
    )
    last_seen: dict[str, float] = {}
    frame_count = 0
    display_frame = None

    while reader.opened:
        frame = reader.read()
        if frame is None:
            time.sleep(0.05)
            continue

        frame = resize_max_width(frame, MAX_DISPLAY_WIDTH)
        frame_count += 1

        if frame_count % CHECK_EVERY_N_FRAMES == 0:
            drawn = alpr.draw_predictions(frame)
            display_frame = drawn.image
            now = time.time()
            for result in drawn.results:
                if result.ocr is None:
                    continue
                plate = result.ocr.text.strip().upper()
                if not plate or last_seen.get(plate, 0) > now - DEDUPE_SECONDS:
                    continue
                last_seen[plate] = now
                ts = datetime.now().strftime("%H:%M:%S")
                if plate in BLACKLIST:
                    print(f"[{name}] {ts} !!! ALERTA - placa en lista negra: {plate} !!!")
                else:
                    print(f"[{name}] {ts} placa detectada: {plate} ({result.ocr.confidence:.2f})")
        elif display_frame is None:
            display_frame = frame

        cv2.imshow(name, display_frame)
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
