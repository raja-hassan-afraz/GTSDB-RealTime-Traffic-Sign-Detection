import argparse
import time
import cv2
from ultralytics import YOLO


def run_inference(weights_path: str, source: str, conf_thresh: float = 0.45):
    model = YOLO(weights_path)
    frame = cv2.imread(source)
    if frame is None:
        raise FileNotFoundError(f"Could not load image from {source}")

    # Warmup pass
    _ = model.predict(source=frame, conf=conf_thresh, imgsz=640, verbose=False)

    start_time = time.perf_counter()
    results = model.predict(source=frame, conf=conf_thresh, imgsz=640, verbose=False)
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    annotated_frame = results[0].plot()
    cv2.putText(
        annotated_frame,
        f"Latency: {latency_ms:.1f} ms",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    print(f"Detections: {len(results[0].boxes)} | Inference Latency: {latency_ms:.2f} ms")
    cv2.imwrite("output_detected.jpg", annotated_frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GTSDB Real-Time Traffic Sign Inference")
    parser.add_argument("--weights", type=str, default="best.pt", help="Path to trained YOLO weights")
    parser.add_argument("--source", type=str, required=True, help="Path to input road image")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
    args = parser.parse_args()

    run_inference(args.weights, args.source, args.conf)
