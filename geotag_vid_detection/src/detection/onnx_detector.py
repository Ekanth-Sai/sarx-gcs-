"""
Pi-Optimized ONNX Runtime Person Detector
Zero-PyTorch dependency, minimal RAM (~60MB), optimized for Raspberry Pi 4/5 CPU.
Supports both YOLO26 end-to-end NMS-free output ([1, 300, 6]) and legacy raw
YOLO11/YOLOv8 output ([1, 84, N_anchors]), filtering exclusively for class 0 ('person').
"""

import os
import time
from typing import List, Optional, Tuple
import cv2
import numpy as np

from ..core.types import Detection, BoundingBox
from .base import BaseDetector


class OnnxPersonDetector(BaseDetector):
    """
    Lightweight, high-speed ONNX Runtime person detector for embedded Raspberry Pi.
    Does NOT require PyTorch or Ultralytics libraries at runtime.
    """

    def __init__(
        self,
        model_path: str = "models/yolo11n_640.onnx",
        confidence_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        num_threads: int = 4,
    ):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.num_threads = num_threads
        self.session = None
        self.input_name = None
        self.input_shape = (640, 640)
        self.last_inference_ms: float = 0.0
        self._init_session()

    def _init_session(self):
        if not os.path.exists(self.model_path):
            # Try finding model in root or parent
            alt_path = os.path.join(os.path.dirname(__file__), "..", "..", self.model_path)
            if os.path.exists(alt_path):
                self.model_path = os.path.abspath(alt_path)
            else:
                raise FileNotFoundError(f"ONNX model file not found: {self.model_path}")

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        # input shape: [1, 3, H, W]
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
            self.input_shape = (inp.shape[3], inp.shape[2])  # (W, H)
        else:
            self.input_shape = (640, 640)

    @staticmethod
    def _letterbox(img: np.ndarray, new_shape: Tuple[int, int] = (640, 640), color=(114, 114, 114)):
        """Resize and pad image while meeting stride-multiple constraints."""
        shape = img.shape[:2]  # [h, w]
        r = min(new_shape[1] / shape[0], new_shape[0] / shape[1])
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[0] - new_unpad[0], new_shape[1] - new_unpad[1]
        dw /= 2
        dh /= 2
        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img, r, (dw, dh)

    def detect(self, image: np.ndarray, frame_idx: int = 0, timestamp: float = 0.0) -> List[Detection]:
        """
        Runs person detection on a single frame.
        Returns list of Detection objects with bounding boxes scaled to original image dimensions.
        """
        if self.session is None:
            self._init_session()

        t_start = time.monotonic()
        orig_h, orig_w = image.shape[:2]

        # 1. Letterbox Preprocessing
        pad_img, ratio, (dw, dh) = self._letterbox(image, self.input_shape)
        # Convert BGR to RGB, normalize [0, 1], transpose to [1, 3, H, W]
        blob = cv2.dnn.blobFromImage(pad_img, 1.0 / 255.0, self.input_shape, swapRB=True)

        # 2. Run ONNX Inference
        outputs = self.session.run(None, {self.input_name: blob})[0]

        # 3. Post-process depending on model head layout:
        #    - YOLO26 end-to-end NMS-free head: [1, N, 6] -> [x1, y1, x2, y2, conf, cls_id]
        #    - Legacy raw head (YOLO11/YOLOv8): [1, 84, N_anchors]
        if outputs.ndim == 3 and outputs.shape[2] == 6:
            return self._postprocess_end2end(outputs[0], ratio, dw, dh, orig_w, orig_h, frame_idx, timestamp, t_start)

        out = outputs[0].T  # [N_anchors, 84]

        # Fast Vectorized Filtering: Person class is index 4
        # Columns: 0=cx, 1=cy, 2=w, 3=h, 4=person_score, ...
        boxes = out[:, :4]
        person_scores = out[:, 4]

        mask = person_scores >= self.confidence_threshold
        if not np.any(mask):
            self.last_inference_ms = (time.monotonic() - t_start) * 1000.0
            return []

        valid_boxes = boxes[mask]
        valid_scores = person_scores[mask]

        # Scale coordinates back to original unpadded frame
        cx = valid_boxes[:, 0]
        cy = valid_boxes[:, 1]
        w = valid_boxes[:, 2]
        h = valid_boxes[:, 3]

        x1 = np.clip((cx - w / 2.0 - dw) / ratio, 0, orig_w)
        y1 = np.clip((cy - h / 2.0 - dh) / ratio, 0, orig_h)
        x2 = np.clip((cx + w / 2.0 - dw) / ratio, 0, orig_w)
        y2 = np.clip((cy + h / 2.0 - dh) / ratio, 0, orig_h)

        # 4. NMS using fast OpenCV C++ backend
        box_w = x2 - x1
        box_h = y2 - y1
        nms_boxes = [[int(x1[i]), int(y1[i]), int(box_w[i]), int(box_h[i])] for i in range(len(valid_scores))]

        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            valid_scores.tolist(),
            self.confidence_threshold,
            self.nms_threshold,
        )

        detections: List[Detection] = []
        if len(indices) == 0:
            self.last_inference_ms = (time.monotonic() - t_start) * 1000.0
            return detections

        for i in indices:
            idx = i[0] if isinstance(i, (list, np.ndarray)) else i
            bbox = BoundingBox(
                xmin=float(x1[idx]),
                ymin=float(y1[idx]),
                xmax=float(x2[idx]),
                ymax=float(y2[idx]),
                confidence=float(valid_scores[idx]),
                class_id=0,
                class_name="person",
            )
            detections.append(Detection(
                bbox=bbox,
                frame_idx=frame_idx,
                timestamp=timestamp,
            ))

        self.last_inference_ms = (time.monotonic() - t_start) * 1000.0
        return detections

    def _postprocess_end2end(
        self,
        preds: np.ndarray,
        ratio: float,
        dw: float,
        dh: float,
        orig_w: int,
        orig_h: int,
        frame_idx: int,
        timestamp: float,
        t_start: float,
    ) -> List[Detection]:
        """Post-processes YOLO26 end-to-end [N, 6] detections (x1, y1, x2, y2, conf, cls_id)."""
        if preds.size == 0:
            self.last_inference_ms = (time.monotonic() - t_start) * 1000.0
            return []

        mask = (preds[:, 4] >= self.confidence_threshold) & (preds[:, 5].astype(int) == 0)
        if not np.any(mask):
            self.last_inference_ms = (time.monotonic() - t_start) * 1000.0
            return []

        valid = preds[mask]
        x1 = np.clip((valid[:, 0] - dw) / ratio, 0, orig_w)
        y1 = np.clip((valid[:, 1] - dh) / ratio, 0, orig_h)
        x2 = np.clip((valid[:, 2] - dw) / ratio, 0, orig_w)
        y2 = np.clip((valid[:, 3] - dh) / ratio, 0, orig_h)
        confs = valid[:, 4]

        detections: List[Detection] = []
        for i in range(len(valid)):
            bbox = BoundingBox(
                xmin=float(x1[i]),
                ymin=float(y1[i]),
                xmax=float(x2[i]),
                ymax=float(y2[i]),
                confidence=float(confs[i]),
                class_id=0,
                class_name="person",
            )
            detections.append(Detection(
                bbox=bbox,
                frame_idx=frame_idx,
                timestamp=timestamp,
            ))

        self.last_inference_ms = (time.monotonic() - t_start) * 1000.0
        return detections
