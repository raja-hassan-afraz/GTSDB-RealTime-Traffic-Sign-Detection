# GTSDB Real-Time Traffic Sign Detection

Traffic sign detection on the [German Traffic Sign Detection Benchmark (GTSDB)](https://benchmark.ini.rub.de/gtsdb_news.html), using PyTorch, Ultralytics YOLOv8 and OpenCV. This is an independent project on balancing accuracy against speed.

## Results

| Metric | Result |
| --- | --- |
| mAP@0.5 | 84.6% |
| Target inference latency | 42 ms per image (about 24 FPS) |
| Input size | 640 × 640 |

<!-- TODO (Raja): add the measured latency and the GPU or CPU it was measured on, the YOLOv8 size (n, s, m), and the number of validation images. -->

> **What is in this repository.** It currently holds the inference script only. The training code, trained weights and evaluation logs are not included yet, so the results above cannot be reproduced from here.

## Method

1. **Data preparation.** Converted the GTSDB `.ppm` images and `gt.txt` annotations to YOLO format, with separate training and validation sets. The signs are grouped as prohibitory, danger and mandatory.
2. **Training.** Fine-tuned YOLOv8 with mosaic augmentation, HSV colour jitter and a cosine learning-rate schedule. The aim was to handle small, distant signs and changing light.
3. **Inference.** Ran detection on road images and measured the time per image.

## Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run detection on one image with your own trained weights:

```bash
python detect.py --weights best.pt --source sample_road.jpg --conf 0.45
```

The script prints the number of detections and the latency, and saves the annotated image as `output_detected.jpg`.

| Option | Default | Meaning |
| --- | --- | --- |
| `--weights` | `best.pt` | Path to trained YOLO weights |
| `--source` | required | Path to a road image |
| `--conf` | `0.45` | Confidence threshold |

## What I learned

This project taught me to judge a model by its latency and memory use as well as its accuracy. That shaped how I deployed object detection on a Raspberry Pi in [VisionSpec](https://github.com/raja-hassan-afraz/VisionSpec), my smart-glasses prototype for visually impaired people.

<!-- TODO (Raja): add two or three example detection images here. -->
