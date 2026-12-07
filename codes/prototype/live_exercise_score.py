"""Webcam exercise classification and continuously refreshed EAAQ estimate."""
from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "codes" / "models"
EXERCISES = {0: "Wrist extension", 1: "Hip flexion"}


class LinearSvmXml:
    """Small fallback reader for the saved binary linear OpenCV SVM model."""

    def __init__(self, path: Path):
        root = ET.parse(path).getroot().find("opencv_ml_svm")
        if root is None or root.findtext("svmType") != "C_SVC":
            raise ValueError("Fallback SVM reader supports the saved C_SVC model only")
        if root.findtext("kernel/type") != "LINEAR":
            raise ValueError("Fallback SVM reader supports the saved LINEAR kernel only")
        self.feature_count = int(root.findtext("var_count", "0"))
        labels = root.find("class_labels/data")
        self.labels = np.fromstring(labels.text if labels is not None else "", sep=" ", dtype=np.int32)
        vectors = root.find("support_vectors")
        decision = root.find("decision_functions/_")
        if vectors is None or decision is None or len(self.labels) != 2:
            raise ValueError("Saved exercise SVM XML is missing its binary decision data")
        support_vectors = [np.fromstring(node.text or "", sep=" ", dtype=np.float32)
                           for node in vectors.findall("_")]
        alpha = np.fromstring(decision.findtext("alpha", ""), sep=" ", dtype=np.float32)
        indexes = np.fromstring(decision.findtext("index", ""), sep=" ", dtype=np.int32)
        self.rho = float(decision.findtext("rho", "0"))
        if len(indexes) != len(alpha) or any(i < 0 or i >= len(support_vectors) for i in indexes):
            raise ValueError("Saved exercise SVM XML has invalid support-vector indexes")
        self.weights = np.zeros(self.feature_count, dtype=np.float32)
        for coefficient, index in zip(alpha, indexes):
            vector = support_vectors[int(index)]
            if vector.size != self.feature_count:
                raise ValueError("Saved exercise SVM support vector has an unexpected size")
            self.weights += coefficient * vector

    def predict(self, samples: np.ndarray) -> tuple[None, np.ndarray]:
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim == 1:
            samples = samples.reshape(1, -1)
        if samples.shape[1] != self.feature_count:
            raise ValueError(f"Expected {self.feature_count} HOG values per frame, received {samples.shape[1]}")
        # OpenCV's binary SVM assigns the first class label to positive decisions.
        decision = samples @ self.weights - self.rho
        labels = np.where(decision > 0, self.labels[0], self.labels[1]).astype(np.float32)
        return None, labels.reshape(-1, 1)


def load_exercise_classifier(path: Path):
    # Some minimal OpenCV wheels omit the ML bindings even though image capture,
    # HOG, and optical flow are available. Parse this saved linear model directly.
    if hasattr(cv2, "ml") and hasattr(cv2.ml, "SVM_load"):
        return cv2.ml.SVM_load(str(path))
    return LinearSvmXml(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--score-every", type=int, default=12, help="Refresh score every N frames")
    args = parser.parse_args()
    try:
        classifier = load_exercise_classifier(MODELS / "exercise_hog_svm.xml")
        reg_bundle = joblib.load(MODELS / "eaaq_model_search.joblib")
    except Exception as exc:
        raise SystemExit(f"Could not load project models from {MODELS}: {exc}")

    size = 64
    hog = cv2.HOGDescriptor((size, size), (16, 16), (8, 8), (8, 8), 9)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}. Check camera permissions or try --camera 1.")
    frames: list[np.ndarray] = []
    grays: list[np.ndarray] = []
    exercise = "Waiting for movement…"
    score_text = "Move clearly in view to begin"
    status = "Camera ready  |  Research demo"
    certainty = 0.0
    counter = 0
    print("Camera active. Press Q or Esc in the video window to quit.")
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        counter += 1
        gray = cv2.cvtColor(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        grays.append(gray)
        frames.append(hog.compute(gray).reshape(-1).astype(np.float32))
        grays, frames = grays[-5:], frames[-5:]
        if len(frames) >= 3 and counter % max(1, args.score_every) == 0:
            per_frame = np.stack(frames).astype(np.float32)
            _, labels = classifier.predict(per_frame)
            votes = labels.reshape(-1).astype(int)
            label = int(np.sum(votes) >= len(votes) / 2)
            agreement = float(np.mean(votes == label))
            flow = []
            motion_levels = []
            for before, after in zip(grays, grays[1:]):
                field = cv2.calcOpticalFlowFarneback(before, after, None, .5, 2, 15, 2, 5, 1.1, 0)
                mag = cv2.magnitude(field[:, :, 0], field[:, :, 1])
                flow.extend([float(np.mean(mag)), float(np.std(mag))])
                motion_levels.append(float(np.mean(mag)))
            # Do not turn a static background or a split vote into an exercise label.
            if agreement < .8:
                exercise, score_text, status = "Checking movement…", "Waiting for a steadier view", "Keep the movement centered in frame"
                certainty = agreement
                continue_display = True
            elif not motion_levels or float(np.mean(motion_levels)) < .20:
                exercise, score_text, status = "No clear movement", "Move clearly in view to begin", "Score is hidden until movement is detected"
                certainty = agreement
                continue_display = True
            else:
                exercise = EXERCISES[label]
                certainty = agreement
                status = f"Stable frame agreement: {agreement:.0%}"
                continue_display = False
            if continue_display:
                # Keep the preview active while waiting, without showing a stale estimate.
                temporal = None
            else:
                temporal = np.concatenate([per_frame.mean(axis=0), per_frame.std(axis=0), np.asarray(flow, dtype=np.float32)])
            if continue_display:
                predicted = None
            else:
                gray_stack = np.stack(grays).astype(np.float32) / 255.0
                pixels = cv2.resize(gray_stack.mean(axis=0), (32, 32), interpolation=cv2.INTER_AREA).reshape(-1)
                feature_set = reg_bundle["feature_set"]
                feat = {"hog": per_frame.mean(axis=0),
                        "temporal": temporal,
                        "visual": np.concatenate([temporal, pixels]),
                        "class_hog": np.concatenate([per_frame.mean(axis=0), [label]]),
                        "class_temporal": np.concatenate([temporal, [label]]),
                        "metadata_temporal": np.concatenate([temporal, [label], [0, 0, 0]])}[feature_set]
                predicted = float(np.clip(reg_bundle["estimator"].predict(feat.reshape(1, -1))[0], 0, 100))
                score_text = f"{predicted:.1f} / 100  ·  experimental estimate"

        display = cv2.flip(frame, 1)
        cv2.rectangle(display, (16, 16), (min(display.shape[1] - 16, 800), 174), (18, 38, 56), -1)
        cv2.putText(display, f"Movement: {exercise}", (34, 52), cv2.FONT_HERSHEY_SIMPLEX, .78, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(display, score_text, (34, 88), cv2.FONT_HERSHEY_SIMPLEX, .62, (105, 225, 190), 2, cv2.LINE_AA)
        cv2.putText(display, status, (34, 122), cv2.FONT_HERSHEY_SIMPLEX, .48, (220, 230, 238), 1, cv2.LINE_AA)
        cv2.putText(display, "Exploratory research display · Not clinical feedback · Q / Esc to close", (34, 151), cv2.FONT_HERSHEY_SIMPLEX, .42, (190, 204, 214), 1, cv2.LINE_AA)
        cv2.imshow("Rehab Assistant | Live Exercise", display)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
