# Member 3 - Bird detection interface (yolo11m.pt).
# Usage:
#     from detect_bird_interface import detect_bird
#     bounding_boxes, cropped_birds = detect_bird("bird.jpg")       # all birds, may be empty
#     bounding_boxes, cropped_birds = detect_bird_safe("bird.jpg")  # never empty
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

# YOLO11m weights: weights/yolov11/best.pt (or best.pt next to this file)
_HERE = Path(__file__).parent
WEIGHTS_PATH = _HERE / "weights" / "yolov11" / "best.pt"
if not WEIGHTS_PATH.exists():
    WEIGHTS_PATH = _HERE / "best.pt"
if not WEIGHTS_PATH.exists():
    raise FileNotFoundError("YOLO11m weights not found. Put best.pt in weights/yolov11/ or next to this file.")
_detector = YOLO(str(WEIGHTS_PATH))

def _as_rgb(image):
    if isinstance(image, (str, Path)):
        bgr = cv2.imread(str(image))
        if bgr is None: raise ValueError(f"Cannot read image: {image}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if isinstance(image, Image.Image): return np.asarray(image.convert("RGB"))
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] not in (3, 4): raise ValueError("Expected (H,W,3) RGB array")
        return image[:, :, :3].astype(np.uint8).copy()
    raise TypeError("Input must be a path, PIL image, or NumPy array")

def detect_bird(image, conf=0.25, iou=0.45, imgsz=640, pad=0.0, max_det=300):
    # Returns (bounding_boxes, cropped_birds) sorted by confidence. Crops are RGB arrays.
    rgb = _as_rgb(image); h, w = rgb.shape[:2]
    result = _detector.predict(rgb, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, verbose=False)[0]
    bounding_boxes, cropped_birds = [], []
    if result.boxes is None: return bounding_boxes, cropped_birds
    order = result.boxes.conf.argsort(descending=True)
    for box, score in zip(result.boxes.xyxy[order].cpu().numpy(), result.boxes.conf[order].cpu().numpy()):
        x1, y1, x2, y2 = box.tolist()
        px, py = pad * (x2 - x1), pad * (y2 - y1)
        x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
        if x2 <= x1 or y2 <= y1: continue
        bounding_boxes.append({"xyxy": [x1, y1, x2, y2], "confidence": float(score), "class_name": "bird"})
        cropped_birds.append(rgb[y1:y2, x1:x2].copy())
    return bounding_boxes, cropped_birds

def detect_bird_safe(image, pad=0.0):
    #  never returns empty lists.
    # If no bird is found, it tries again with a lower confidence, then with a bigger image,
    # and at the end it uses the whole image as the crop.
    # You can tell which step worked from boxes[0]["confidence"]:
    # >= 0.25 normal detection, < 0.25 lower-confidence retry, 0.0 whole image.
    rgb = _as_rgb(image)
    boxes, crops = detect_bird(rgb, pad=pad)
    if boxes:
        return boxes, crops
    boxes, crops = detect_bird(rgb, conf=0.05, pad=pad)
    if boxes:
        return boxes[:1], crops[:1]
    boxes, crops = detect_bird(rgb, conf=0.05, imgsz=960, pad=pad)
    if boxes:
        return boxes[:1], crops[:1]
    h, w = rgb.shape[:2]
    return [{"xyxy": [0, 0, w, h], "confidence": 0.0, "class_name": "bird"}], [rgb.copy()]

def save_detection_visualization(image, out_path, conf=0.25):
    # Draws predicted boxes and saves the image (used by the integrated test pipeline).
    rgb = _as_rgb(image); vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    boxes, _ = detect_bird(rgb, conf=conf)
    for b in boxes:
        x1, y1, x2, y2 = b["xyxy"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(vis, f"bird {b['confidence']:.2f}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(str(out_path), vis)
    return boxes
