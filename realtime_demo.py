"""Real-time demo of the fine-tuned YOLOv8 (VisDrone) model.

Shows live detections (boxes, class labels, confidence) with an FPS counter and records the
annotated output to an MP4 whose length matches the real running time (default 20 s).

Usage:
    pip install ultralytics opencv-python
    python realtime_demo.py --weights best.pt --source 0                 # laptop webcam
    python realtime_demo.py --weights best.pt --source drone_clip.mp4    # video stream in real time
    python realtime_demo.py --weights best.pt --source rtsp://...        # IP / phone camera stream
Press  q  to stop early.

GPU tip: if the script prints "Device: CPU" on a laptop with an NVIDIA GPU, install the CUDA build of PyTorch:
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
"""
import argparse, time
from collections import deque

import cv2
import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--source", default="0", help="webcam index, video file or stream URL")
    ap.add_argument("--imgsz", type=int, default=640, help="same size as training")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--seconds", type=float, default=20, help="length of the recording")
    ap.add_argument("--width", type=int, default=1280, help="resize frames to this width (4K clips are slow)")
    ap.add_argument("--out_fps", type=float, default=20, help="frame rate of the saved video")
    ap.add_argument("--out", default="demo_realtime_detection.mp4")
    ap.add_argument("--no-show", action="store_true", help="don't open a window (headless)")
    a = ap.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(a.weights)
    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source {a.source}")
    is_file = isinstance(src, str) and not src.lower().startswith(("rtsp", "http"))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("No frames from source")
    scale = min(1.0, a.width / frame.shape[1])
    size = (int(frame.shape[1] * scale), int(frame.shape[0] * scale))
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.out_fps, size)
    font = max(0.6, size[0] / 1600)

    dev_name = "GPU " + torch.cuda.get_device_name(0) if device == 0 else "CPU"
    print(f"Device: {dev_name} | frames resized to {size[0]}x{size[1]} | recording {a.seconds}s -> {a.out}")
    if device == "cpu":
        print("Running on CPU: FPS will be low. See the GPU tip at the top of this file.")

    fps_hist = deque(maxlen=30)
    t_start = time.time()
    written = n = 0
    while ok:
        t0 = time.time()
        if scale < 1:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device=device, verbose=False)[0]
        vis = r.plot(line_width=2)
        fps_hist.append(1.0 / max(time.time() - t0, 1e-6))
        fps = sum(fps_hist) / len(fps_hist)
        n += 1

        lines = [f"FPS: {fps:5.1f}   inference: {r.speed['inference']:.1f} ms   device: {dev_name}",
                 f"objects: {len(r.boxes)}   model: fine-tuned YOLOv8s (VisDrone)"]
        for i, txt in enumerate(lines):
            y = int(30 * font) + i * int(32 * font)
            cv2.putText(vis, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, font, (0, 255, 0), 2, cv2.LINE_AA)

        # write frames by wall-clock time, so the saved video lasts as long as the real run
        elapsed = time.time() - t_start
        target = int(elapsed * a.out_fps) + 1
        while written < target:
            writer.write(vis); written += 1

        if not a.no_show:
            cv2.imshow("Real-time detection (q to quit)", vis)
            wait = max(1, int(1000 / src_fps - (time.time() - t0) * 1000)) if is_file else 1
            if cv2.waitKey(wait) & 0xFF == ord("q"):
                break
        if elapsed >= a.seconds:
            break
        ok, frame = cap.read()
        if not ok and is_file:              # short clip: loop it until the recording time is reached
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, frame = cap.read()

    cap.release(); writer.release(); cv2.destroyAllWindows()
    print(f"Saved {a.out}: {written / a.out_fps:.1f} s video, {n} frames processed, mean FPS {n / (time.time() - t_start):.1f}")


if __name__ == "__main__":
    main()
