import hashlib
import json
import os
import time
import uuid

import requests
from dotenv import load_dotenv

load_dotenv()

APP_ID = os.environ["IMOU_APP_ID"]
APP_SECRET = os.environ["IMOU_APP_SECRET"]
API_HOST = os.environ.get("IMOU_API_HOST", "https://openapi-sg.easy4ip.com")

DEVICES = json.loads(os.environ["IMOU_DEVICES"])


def _sign(ts: int, nonce: str) -> str:
    raw = f"time:{ts},nonce:{nonce},appSecret:{APP_SECRET}"
    return hashlib.md5(raw.encode()).hexdigest()


def call(method: str, params: dict, token: str | None = None) -> dict:
    ts = int(time.time())
    nonce = str(uuid.uuid4())
    body = {
        "system": {
            "ver": "1.0",
            "appId": APP_ID,
            "sign": _sign(ts, nonce),
            "time": ts,
            "nonce": nonce,
        },
        "id": str(uuid.uuid4()),
        "params": {**params, **({"token": token} if token else {})},
    }
    resp = requests.post(f"{API_HOST}/openapi/{method}", json=body, timeout=10)
    resp.raise_for_status()
    result = resp.json().get("result", {})
    if result.get("code") != "0":
        raise RuntimeError(f"{method} failed: {result}")
    return result["data"]


def get_access_token() -> str:
    return call("accessToken", {})["accessToken"]


def get_live_stream_url(token: str, device_id: str, channel_id: str = "0") -> str:
    try:
        data = call(
            "bindDeviceLive",
            {"deviceId": device_id, "channelId": channel_id, "streamId": 0},
            token=token,
        )
    except RuntimeError as e:
        if "LV1001" not in str(e):
            raise
        data = call(
            "getLiveStreamInfo",
            {"deviceId": device_id, "channelId": channel_id},
            token=token,
        )
    for stream in data["streams"]:
        if stream["hls"].startswith("https"):
            return stream["hls"]
    return data["streams"][0]["hls"]


if __name__ == "__main__":
    token = get_access_token()
    for device in DEVICES:
        url = get_live_stream_url(token, device["id"], device["channel"])
        print(f"{device['name']}: {url}")
