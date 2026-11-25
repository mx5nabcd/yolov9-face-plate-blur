"""Blur faces and license plates in an image or recorded video using GELAN-C."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "gelan-c-face-license.onnx"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ("face", "license")
MODEL_SIZE = 640


def prepare_input(frame):
    """Resize with preserved aspect ratio and pad to the fixed ONNX input shape."""
    height, width = frame.shape[:2]
    scale = min(MODEL_SIZE / width, MODEL_SIZE / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
    left = (MODEL_SIZE - size[0]) // 2
    top = (MODEL_SIZE - size[1]) // 2
    canvas = np.full((MODEL_SIZE, MODEL_SIZE, 3), 114, dtype=np.uint8)
    canvas[top:top + size[1], left:left + size[0]] = resized
    blob = cv2.dnn.blobFromImage(canvas, scalefactor=1 / 255, swapRB=True)
    return blob, scale, left, top


def decode(output, frame_size, scale, left, top, conf, iou):
    """Recover frame coordinates after per-class non-maximum suppression."""
    if output.ndim != 3 or output.shape[:2] != (1, 4 + len(CLASS_NAMES)):
        raise ValueError(f"Expected model output [1, 6, N], received {output.shape}")
    rows = output[0].T
    classes = rows[:, 4:].argmax(axis=1)
    scores = rows[:, 4:].max(axis=1)
    keep = (scores > conf) & (rows[:, 2] > 0) & (rows[:, 3] > 0)
    boxes = rows[keep, :4].copy()
    scores, classes = scores[keep], classes[keep]
    boxes[:, :2] -= boxes[:, 2:] / 2  # center xywh to top-left xywh for OpenCV NMS

    selected = []
    for class_id in range(len(CLASS_NAMES)):
        indices = np.flatnonzero(classes == class_id)
        if indices.size:
            survivors = cv2.dnn.NMSBoxes(boxes[indices].tolist(), scores[indices].tolist(), conf, iou)
            selected.extend(indices[np.asarray(survivors, dtype=int).ravel()])

    height, width = frame_size
    detections = []
    for index in sorted(selected, key=lambda idx: scores[idx], reverse=True):
        x, y, w, h = boxes[index]
        corners = (np.array([x, y, x + w, y + h]) - [left, top, left, top]) / scale
        x1, y1, x2, y2 = np.clip(np.rint(corners), 0, [width, height, width, height]).astype(int)
        if x2 > x1 and y2 > y1:
            detections.append((x1, y1, x2, y2, classes[index], scores[index]))
    return detections


def blur_frame(frame, net, conf, iou, show_boxes):
    blob, scale, left, top = prepare_input(frame)
    net.setInput(blob)
    detections = decode(net.forward(), frame.shape[:2], scale, left, top, conf, iou)
    for x1, y1, x2, y2, _, _ in reversed(detections):
        region = frame[y1:y2, x1:x2]
        region[:] = cv2.blur(region, (20, 20))
    if show_boxes:
        for x1, y1, x2, y2, class_id, score in detections:
            color = (177, 218, 56) if class_id == 0 else (63, 185, 255)
            cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), color, 2)
            label = f"{CLASS_NAMES[class_id]} {score:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.5, min(frame.shape[:2]) / 1000)
            (label_w, label_h), baseline = cv2.getTextSize(label, font, font_scale, 1)
            tag_height = label_h + baseline + 6
            tag_x = min(x1, max(0, frame.shape[1] - label_w - 8))
            tag_y = y1 - tag_height if y1 >= tag_height else y1
            cv2.rectangle(frame, (tag_x, tag_y), (tag_x + label_w + 8, tag_y + tag_height), color, -1)
            cv2.putText(frame, label, (tag_x + 4, tag_y + label_h + 3), font, font_scale,
                        (25, 28, 28), 1, cv2.LINE_AA)
    return len(detections)


def process_video(source, destination, process):
    capture = cv2.VideoCapture(str(source))
    writer = None
    frames = detections = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("The source video has no usable frame rate.")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            if writer is None:
                # MP4 encoders use even dimensions. Pad odd edges to retain every pixel.
                size = (width + width % 2, height + height % 2)
                writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not writer.isOpened():
                    raise ValueError("Could not open the MP4 video encoder.")
            detections += process(frame)
            if height % 2 or width % 2:
                frame = cv2.copyMakeBorder(frame, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
            writer.write(frame)
            frames += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if frames == 0:
        raise ValueError(f"The video contains no readable frames: {source}")
    return frames, detections


def run(args):
    if not args.input.is_file():
        raise ValueError(f"Input file not found: {args.input}")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Choose a different path for the output.")
    if not args.model.is_file():
        raise ValueError(f"Model file not found: {args.model}")
    image_input = args.input.suffix.lower() in IMAGE_TYPES
    suffix = args.output.suffix.lower()
    if image_input and suffix not in IMAGE_TYPES:
        raise ValueError("Choose a JPEG, PNG, BMP or WebP output for an image.")
    if not image_input and suffix != ".mp4":
        raise ValueError("Use an .mp4 output for video.")
    if not (0 <= args.conf <= 1 and 0 <= args.iou <= 1):
        raise ValueError("Confidence and IoU thresholds must be between 0 and 1.")

    net = cv2.dnn.readNetFromONNX(np.fromfile(args.model, dtype=np.uint8))

    def process(frame):
        return blur_frame(frame, net, args.conf, args.iou, args.show_boxes)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        destination = Path(staging) / ("result" + suffix)
        if image_input:
            frame = cv2.imdecode(np.fromfile(args.input, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Could not decode image: {args.input}")
            frames, detections = 1, process(frame)
            ok, encoded = cv2.imencode(suffix, frame)
            if not ok:
                raise ValueError(f"Could not encode image as {suffix}")
            encoded.tofile(destination)
        else:
            frames, detections = process_video(args.input, destination, process)
        destination.replace(args.output)
    print(f"{args.output} | frames: {frames}, blurred regions: {detections}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Source image or video file")
    parser.add_argument("output", type=Path, help="Result image or silent MP4")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Face/license ONNX model")
    parser.add_argument("--conf", type=float, default=0.25, help="Minimum class confidence (default 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default 0.45)")
    parser.add_argument("--show-boxes", action="store_true", help="Draw labels and boxes after blurring")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")
