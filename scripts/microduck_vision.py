"""Detect sports balls from a camera JPEG. Coordinates are pixels in the input frame."""

from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)


class BallDetector:
    def __init__(self):
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        self.ball_id = weights.meta["categories"].index("sports ball")
        self.transform = weights.transforms()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights).eval().to(self.device)

    @torch.inference_mode()
    def detect(self, jpeg):
        with Image.open(BytesIO(jpeg)) as source:
            if source.format != "JPEG" or source.size != (320, 240):
                raise ValueError("Expected a 320 x 240 JPEG")
            image = source.convert("RGB")
        result = self.model([self.transform(image).to(self.device)])[0]
        keep = (result["labels"] == self.ball_id) & (result["scores"] >= 0.35)
        boxes = result["boxes"][keep].round().int().tolist()
        scores = result["scores"][keep].tolist()
        pixels = np.asarray(image, dtype=np.int16)
        detections = []
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = box
            crop = pixels[y1:y2, x1:x2]
            if not crop.size:
                continue
            red, green, blue = crop.transpose(2, 0, 1)
            red_fraction = ((red > blue + 35) & (red > green + 25)).mean()
            blue_fraction = ((blue > red + 35) & (blue > green + 15)).mean()
            color = "未知"
            if max(red_fraction, blue_fraction) >= 0.06:
                color = "红" if red_fraction > blue_fraction else "蓝"
            detections.append({"box": box, "score": round(score, 3), "color": color,
                               "center_x": round((x1 + x2) / 2)})
        return detections


@lru_cache(maxsize=1)
def _worker_detector():
    return BallDetector()


def detect_camera_frame(jpeg):
    return _worker_detector().detect(jpeg)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Inspect a saved MicroDuck camera frame.")
    parser.add_argument("jpeg", type=Path, help="320 x 240 camera JPEG")
    args = parser.parse_args()
    print(json.dumps(detect_camera_frame(args.jpeg.read_bytes()), ensure_ascii=False, indent=2))
