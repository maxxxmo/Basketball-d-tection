from ultralytics import YOLO
from pathlib import Path
import shutil
import csv


MODEL_PATH = "./active_learning_yolo_v2_1/baseline_minimal_v2/weights/best.pt"
IMAGES_DIR = Path("./data/frames_output_4")
OUTPUT_DIR = Path("./active_learning_output_4")

BALL_CLASS_NAME = "ball"
CONF_LOW  = 0.15
CONF_HIGH = 0.40

IMG_SIZE = 640

# output directories
TO_ANNOTATE_NO_BALL = OUTPUT_DIR / "to_annotate" / "no_ball"
TO_ANNOTATE_LOW_CONF = OUTPUT_DIR / "to_annotate" / "low_conf"
IGNORED_HIGH_CONF = OUTPUT_DIR / "ignored_high_conf"

for d in [
    TO_ANNOTATE_NO_BALL,
    TO_ANNOTATE_LOW_CONF,
    IGNORED_HIGH_CONF,
]:
    d.mkdir(parents=True, exist_ok=True)

# LOAD MODEL baseline minimal
model = YOLO(MODEL_PATH)
class_names = model.names
ball_class_id = [k for k, v in class_names.items() if v == BALL_CLASS_NAME][0]


csv_path = OUTPUT_DIR / "predictions.csv"
csv_file = open(csv_path, mode="w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["image", "ball_detected", "max_ball_conf", "decision"])

# Inference of images

images = sorted(IMAGES_DIR.glob("frame_*.jpg"))

for img_path in images:
    results = model.predict(
        source=str(img_path),
        imgsz=IMG_SIZE,
        conf=0.01,
        verbose=False
    )

    boxes = results[0].boxes

    ball_confs = []

    if boxes is not None:
        for cls, conf in zip(boxes.cls, boxes.conf):
            if int(cls) == ball_class_id:
                ball_confs.append(float(conf))

    # DECISION
    if len(ball_confs) == 0:
        decision = "annotate_no_ball"
        shutil.copy(img_path, TO_ANNOTATE_NO_BALL / img_path.name)
        csv_writer.writerow([img_path.name, False, 0.0, decision])

    else:
        max_conf = max(ball_confs)
        if CONF_LOW <= max_conf < CONF_HIGH:
            decision = "annotate_low_conf"
            shutil.copy(img_path, TO_ANNOTATE_LOW_CONF / img_path.name)
            csv_writer.writerow([img_path.name, True, max_conf, decision])
        else:
            decision = "ignore_high_conf"
            shutil.copy(img_path, IGNORED_HIGH_CONF / img_path.name)
            csv_writer.writerow([img_path.name, True, max_conf, decision])

csv_file.close()
