"""
FastAPI Web UI Server for interactive light control and live stream.
"""

import time
import os
from typing import Dict, Any
import numpy as np
import cv2
from fastapi import FastAPI, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from lighting_engine.core.pipeline import AsyncPipeline
from lighting_engine.core.light import VirtualLight, LightType

app = FastAPI(title="AI Virtual Lighting Engine UI")
pipeline = AsyncPipeline(backend_name="FastRelighter")

# Ensure static dir
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)


class LightUpdateRequest(BaseModel):
    x: float
    y: float
    z: float
    intensity: float
    radius: float
    r: float
    g: float
    b: float


class ModeUpdateRequest(BaseModel):
    mode: str


class BackendUpdateRequest(BaseModel):
    backend: str


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = os.path.join(static_dir, "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r") as f:
            return f.read()
    return "<h1>AI Virtual Lighting Engine Dashboard</h1>"


def generate_mjpeg_frames():
    frame_id = 0
    while True:
        frame_id += 1
        # Synthetic camera test frame (bright studio background + upper body portrait)
        h, w = 720, 1280
        frame = np.ones((h, w, 3), dtype=np.uint8) * 180
        # Draw torso and face
        cv2.rectangle(frame, (w // 2 - 220, h // 2 + 50), (w // 2 + 220, h), (90, 110, 140), -1)
        cv2.ellipse(frame, (w // 2, h // 2 - 70), (140, 180), 0, 0, 360, (220, 185, 160), -1)
        # Hair
        cv2.ellipse(frame, (w // 2, h // 2 - 130), (150, 100), 0, 180, 360, (40, 30, 20), -1)

        output = pipeline.process_single_frame(frame_id, frame)
        ret, jpeg = cv2.imencode('.jpg', cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
        if not ret:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        time.sleep(0.033)


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_mjpeg_frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/light")
def update_light(req: LightUpdateRequest):
    key_light = pipeline.lighting_engine.get_light("key_light")
    if key_light is None:
        key_light = VirtualLight(id="key_light")
        pipeline.lighting_engine.add_light(key_light)

    key_light.set_position(req.x, req.y, req.z)
    key_light.set_intensity(req.intensity)
    key_light.set_radius(req.radius)
    key_light.set_color(req.r, req.g, req.b)
    return {"status": "success", "light": pipeline.lighting_engine.to_dict()}


@app.post("/api/mode")
def update_mode(req: ModeUpdateRequest):
    pipeline.mode = req.mode
    return {"status": "success", "mode": pipeline.mode}


@app.post("/api/backend")
def update_backend(req: BackendUpdateRequest):
    success = pipeline.set_backend(req.backend)
    return {"status": "success" if success else "error", "backend": pipeline.active_backend_name}


@app.get("/api/metrics")
def get_metrics():
    metrics = pipeline.pipeline_metrics.copy()
    metrics["backend"] = pipeline.active_backend_name
    return metrics
