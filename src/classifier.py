"""Edge classifier: loads an ONNX model and classifies a single frame.

Designed to run on a Raspberry Pi-class device with ONNX Runtime on CPU.
No weights are bundled — the model path is taken from config and a clear,
actionable error is raised when the file is missing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

MODEL_DOWNLOAD_HINT = (
    "ONNX model not found at: {path}\n"
    "No weights ship with this reference repo. Download a public classification "
    "model and set its path in config.yaml.\n"
    "Example — MobileNet v2 from the ONNX Model Zoo:\n"
    "  https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet\n"
    "  (e.g. mobilenetv2-12.onnx). Then: mkdir -p models && mv mobilenetv2-12.onnx models/"
)


@dataclass
class ClassificationResult:
    """A single classification outcome."""

    label: str
    confidence: float
    class_index: int


def load_labels(path: str) -> List[str]:
    """Load class names from a newline-separated file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Labels file not found: {path}. Provide one class name per line."
        )
    with open(path, "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


class EdgeClassifier:
    """Loads an ONNX model and runs inference on preprocessed frames."""

    def __init__(
        self,
        model_path: str,
        labels: Sequence[str],
        input_size: Tuple[int, int] = (224, 224),
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
        apply_softmax: bool = True,
        input_name: Optional[str] = None,
    ) -> None:
        # Import here so that importing the module (e.g. for unit tests of the
        # decision logic) does not require onnxruntime to be installed.
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "onnxruntime is required for inference. Install it via "
                "`pip install -r requirements.txt`."
            ) from exc

        if not os.path.isfile(model_path):
            raise FileNotFoundError(MODEL_DOWNLOAD_HINT.format(path=model_path))

        self.labels = list(labels)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
        self.apply_softmax = apply_softmax

        # CPU is the realistic target for Raspberry Pi-class hardware.
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = input_name or self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Resize, normalize and convert an HWC BGR/RGB frame to NCHW float32.

        Accepts a numpy array as produced by OpenCV (HWC). Color order is
        assumed RGB; the pipeline converts BGR→RGB before calling this.
        """
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "opencv-python is required for preprocessing. Install it via "
                "`pip install -r requirements.txt`."
            ) from exc

        h, w = self.input_size
        resized = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
        chw = resized.astype(np.float32) / 255.0
        chw = np.transpose(chw, (2, 0, 1))  # HWC -> CHW
        chw = (chw - self.mean) / self.std
        return np.expand_dims(chw, axis=0).astype(np.float32)  # NCHW

    def infer(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run the ONNX model, return a 1-D vector of per-class scores."""
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
        scores = np.asarray(outputs[0]).reshape(-1)
        if self.apply_softmax:
            scores = _softmax(scores)
        return scores

    def classify(self, frame: np.ndarray) -> ClassificationResult:
        """Full path: preprocess a frame, run inference, return top-1 result."""
        scores = self.infer(self.preprocess(frame))
        idx = int(np.argmax(scores))
        label = self.labels[idx] if idx < len(self.labels) else f"class_{idx}"
        return ClassificationResult(
            label=label,
            confidence=float(scores[idx]),
            class_index=idx,
        )
