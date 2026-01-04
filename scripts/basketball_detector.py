import cv2
import json
from ultralytics import YOLO
from pathlib import Path
from tqdm import tqdm
import torch

class BasketBallDetector:
    def __init__(
        self,
        model_path: str,
        conf: float = 0.2,  # seuil global YOLO
        conf_thresholds: dict = None,  # seuils par classe
        imgsz: int = 640,
        batch_size: int = 8,
        device: str | None = None
    ):
        # Charger le modèle
        self.model = YOLO(model_path)

        # Device handling
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)

        # Attributs
        self.conf = conf
        self.conf_thresholds = conf_thresholds or {
            "corner1": 0.5,
            "corner2": 0.5,
            "corner3": 0.5,
            "corner4": 0.5,
            "ft_left": 0.8,
            "ft_righ": 0.8,
            "center_circle": 0.8,
            "players": 0.7,
            "ball": 0.2
        }
        self.imgsz = imgsz
        self.batch_size = batch_size
        self.class_names = self.model.names

    def process(self, input_video: str, output_video: str, output_json: str):
        cap = cv2.VideoCapture(input_video)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video {input_video}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        Path(output_video).parent.mkdir(parents=True, exist_ok=True)
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)

        writer = cv2.VideoWriter(
            output_video,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        all_detections = []

        batch_frames = []
        batch_ids = []
        frame_id = 0

        with tqdm(total=total_frames, desc="Processing video") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                batch_frames.append(frame)
                batch_ids.append(frame_id)
                frame_id += 1

                if len(batch_frames) == self.batch_size:
                    self._process_batch(batch_frames, batch_ids, writer, all_detections)
                    pbar.update(len(batch_frames))
                    batch_frames, batch_ids = [], []

            # Last incomplete batch
            if batch_frames:
                self._process_batch(batch_frames, batch_ids, writer, all_detections)
                pbar.update(len(batch_frames))

        cap.release()
        writer.release()

        with open(output_json, "w") as f:
            json.dump(all_detections, f, indent=2)

        print(f"Video saved to: {output_video}")
        print(f"Detections saved to: {output_json}")

    def _process_batch(self, frames, frame_ids, writer, all_detections):
        # YOLO inference (conf global)
        results = self.model(
            frames,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False
        )

        for frame, frame_id, r in zip(frames, frame_ids, results):
            frame_detections = []

            if r.boxes is not None:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf_score = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    label = self.class_names[cls_id]

                    # Filtrage selon seuil spécifique par classe
                    class_threshold = self.conf_thresholds.get(label, 0.5)
                    if conf_score < class_threshold:
                        continue

                    frame_detections.append({
                        "frame_id": frame_id,
                        "class": label,
                        "confidence": conf_score,
                        "bbox": [x1, y1, x2, y2]
                    })

                    # Dessiner box + label
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"{label} {conf_score:.2f}",
                        (x1, max(y1 - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1
                    )

            all_detections.append({
                "frame_id": frame_id,
                "detections": frame_detections
            })

            writer.write(frame)
