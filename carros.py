import time
from datetime import datetime

import cv2
from fast_alpr import ALPR
from ultralytics import YOLO

from imou_client import DEVICES, get_access_token, get_live_stream_url
from video_reader import LatestFrameReader, resize_max_width

# COCO class ids
VEHICLE_CLASS_NAMES = {2: "carro", 3: "moto", 5: "autobus", 7: "camion"}
VEHICLE_COLORS = {
    "carro": (0, 255, 0),  # verde
    "moto": (0, 165, 255),  # naranja
    "autobus": (255, 0, 0),  # azul
    "camion": (0, 0, 255),  # rojo
}

MAX_DISPLAY_WIDTH = 1600
INFERENCE_SIZE = 1280  # resolucion que ve el modelo, no solo la ventana
PLATE_CHECK_EVERY_N_FRAMES = 3  # leer placa es caro, no hace falta cada frame
PLATE_CROP_MIN_WIDTH = 400  # zoom minimo del recorte del carro antes de leer placa
BOX_PADDING = 10


def crop_vehicle(frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, x1 - BOX_PADDING)
    y1 = max(0, y1 - BOX_PADDING)
    x2 = min(w, x2 + BOX_PADDING)
    y2 = min(h, y2 + BOX_PADDING)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop_w = crop.shape[1]
    if crop_w < PLATE_CROP_MIN_WIDTH:
        scale = PLATE_CROP_MIN_WIDTH / crop_w
        crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)))
    return crop


def watch_camera(device: dict, token: str) -> None:
    name = device["name"]
    url = get_live_stream_url(token, device["id"], device["channel"])
    reader = LatestFrameReader(url).start()
    if not reader.opened:
        print(f"[{name}] no se pudo abrir el stream")
        return

    model = YOLO("yolov8n.pt")
    alpr = ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-xs-v2-global-model",
    )
    last_counts: dict[str, int] = {}
    frame_count = 0

    while reader.opened:
        frame = reader.read()
        if frame is None:
            time.sleep(0.05)
            continue

        frame = resize_max_width(frame, MAX_DISPLAY_WIDTH)
        frame_count += 1
        check_plates = frame_count % PLATE_CHECK_EVERY_N_FRAMES == 0

        results = model(
            frame, classes=list(VEHICLE_CLASS_NAMES), verbose=False, imgsz=INFERENCE_SIZE
        )[0]

        counts: dict[str, int] = {}
        display = frame.copy()

        for box, cls_id in zip(results.boxes.xyxy.tolist(), results.boxes.cls.tolist()):
            label = VEHICLE_CLASS_NAMES[int(cls_id)]
            counts[label] = counts.get(label, 0) + 1
            color = VEHICLE_COLORS[label]
            x1, y1, x2, y2 = (int(v) for v in box)
            text = label

            if check_plates:
                crop = crop_vehicle(frame, (x1, y1, x2, y2))
                if crop is not None:
                    plate_results = alpr.predict(crop)
                    if plate_results and plate_results[0].ocr:
                        text = f"{label} {plate_results[0].ocr.text.strip().upper()}"

            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            text_pos = (x1, max(0, y1 - 8))
            cv2.putText(
                display, text, text_pos,
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4,
            )
            cv2.putText(
                display, text, text_pos,
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
            )

        if counts != last_counts:
            last_counts = counts
            ts = datetime.now().strftime("%H:%M:%S")
            if counts:
                detail = ", ".join(f"{n} {label}" for label, n in counts.items())
                print(f"[{name}] {ts} {detail}")
            else:
                print(f"[{name}] {ts} sin vehiculos")

        cv2.imshow(name, display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if not reader.opened:
        print(f"[{name}] se perdio la senal")
    reader.stop()
    cv2.destroyWindow(name)


def main() -> None:
    token = get_access_token()
    watch_camera(DEVICES[0], token)


if __name__ == "__main__":
    main()
