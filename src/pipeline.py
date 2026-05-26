"""Main edge pipeline: capture -> classify -> autonomous decision -> output.

Frame sources (mutually exclusive):
  --image PATH    classify a single image file (no camera needed)
  --video PATH    iterate over frames of a video file
  --camera INDEX  open a live camera (e.g. 0 on Raspberry Pi / USB)

Usage:
  python -m src.pipeline --image sample/test.jpg --config config.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Iterator, Optional

import yaml

from src.classifier import EdgeClassifier, load_labels
from src.decision import Action, DecisionEngine

logger = logging.getLogger("edge-ai-demo")


def load_config(path: str) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _iter_frames(args: argparse.Namespace) -> Iterator["object"]:
    """Yield frames (numpy arrays, RGB) from the selected source."""
    import cv2  # local import: keeps decision tests free of OpenCV

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return

    source: object = args.video if args.video else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open frame source: {source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)

    model_cfg = cfg.get("model", {})
    labels = load_labels(cfg.get("labels", {}).get("path", "labels.txt"))

    classifier = EdgeClassifier(
        model_path=model_cfg.get("path", "models/model.onnx"),
        labels=labels,
        input_size=tuple(model_cfg.get("input_size", [224, 224])),
        mean=model_cfg.get("mean", [0.485, 0.456, 0.406]),
        std=model_cfg.get("std", [0.229, 0.224, 0.225]),
        apply_softmax=bool(model_cfg.get("apply_softmax", True)),
        input_name=model_cfg.get("input_name"),
    )
    engine = DecisionEngine.from_config(cfg.get("decision", {}))

    frame_no = 0
    for frame in _iter_frames(args):
        frame_no += 1
        result = classifier.classify(frame)
        decision = engine.decide(result.label, result.confidence)

        line = (
            f"frame={frame_no} label={decision.label} "
            f"conf={decision.confidence:.3f} action={decision.action.value} "
            f"({decision.reason})"
        )
        if decision.action == Action.ALERT:
            logger.warning(line)
        elif decision.action == Action.IGNORE:
            logger.debug(line)
        else:
            logger.info(line)

        if args.max_frames and frame_no >= args.max_frames:
            break

    if frame_no == 0:
        logger.warning("No frames processed.")
        return 1
    logger.info("Processed %d frame(s).", frame_no)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Edge-AI classification pipeline for UAVs (reference implementation)."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="Path to a single image file (no camera).")
    src.add_argument("--video", help="Path to a video file.")
    src.add_argument(
        "--camera",
        type=int,
        help="Camera index for a live source (e.g. 0).",
    )
    p.add_argument("--config", default="config.yaml", help="Path to config.yaml.")
    p.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 = no limit, default).",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return p


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    try:
        return run(args)
    except (FileNotFoundError, RuntimeError, ImportError) as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
