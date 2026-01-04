import mlflow
from ultralytics import YOLO
from pathlib import Path
import multiprocessing
import numpy as np

def main():
    
    # After active learning
    DATASET_YAML = "active_dataset_splitted/data.yaml"
    MODEL_NAME = "yolo11m.pt"
    PROJECT_NAME = "active_learning_yolo_v2_1"  # YOLO saves artifacts here
    EXPERIMENT_NAME = "active_learning_yolo_v2_1"  # MLflow experiment for all runs
    RUN_NAME = "baseline_minimal_v2"  # change for each Active Learning iteration
    
    
    EPOCHS = 100
    IMG_SIZE = 640
    BATCH_SIZE = 16

    # ============================
    # SET MLflow BACKEND STORE
    # ============================
    mlflow.set_tracking_uri(
        r"sqlite:///C:/Users/maxmo/Documents/Max/basket_tracking/runs/mlflow/mlflow.db"
    )

    # create or get experiment
    try:
        mlflow.set_experiment(EXPERIMENT_NAME)
    except mlflow.exceptions.MlflowException:
        mlflow.create_experiment(EXPERIMENT_NAME)
        mlflow.set_experiment(EXPERIMENT_NAME)

    # START RUN
    with mlflow.start_run(run_name=RUN_NAME):
        mlflow.log_params({
            "model": MODEL_NAME,
            "epochs": EPOCHS,
            "img_size": IMG_SIZE,
            "batch_size": BATCH_SIZE,
            "dataset_yaml": DATASET_YAML
        })

        # Train YOLO
        model = YOLO(MODEL_NAME)
        results = model.train(
            data=DATASET_YAML,            
            epochs=EPOCHS,
            imgsz=IMG_SIZE,
            batch=BATCH_SIZE,
            project=PROJECT_NAME,
            name=RUN_NAME,
            exist_ok=True,

        )

        # Log global metrics with name and value
        metrics_dict = results.results_dict
        for k, v in metrics_dict.items():
            safe_key = ''.join([c if c.isalnum() or c in "_-./ " else "_" for c in k])
            try:
                if isinstance(v, (list, tuple, np.ndarray)):
                    v = float(np.mean(v))
                else:
                    v = float(v)
                mlflow.log_metric(safe_key, v)
            except (ValueError, TypeError):
                continue

        # Log metrics per class
        if hasattr(results, "names"):
            for cls_id, cls_name in results.names.items():
                try:
                    cls_metrics = results.class_result(cls_id)
                    for metric_name, value in cls_metrics.items():
                        if metric_name == 'name':
                            continue
                        if isinstance(value, (list, tuple, np.ndarray)):
                            value = float(np.mean(value))
                        else:
                            value = float(value)
                        safe_key = f"{cls_name}_{metric_name}"
                        safe_key = ''.join([c if c.isalnum() or c in "_-./ " else "_" for c in safe_key])
                        mlflow.log_metric(safe_key, value)
                except Exception:
                    continue

        # Log artifacts (model weights)
        weights_dir = Path(PROJECT_NAME) / RUN_NAME / "weights"
        for model_file in ["best.pt"]:
            model_path = weights_dir / model_file
            if model_path.exists():
                mlflow.log_artifact(str(model_path), artifact_path="weights")

        # Log validation images
        val_images_dir = Path(PROJECT_NAME) / RUN_NAME / "val_batch0_imgs"
        if val_images_dir.exists():
            for img_path in val_images_dir.glob("*.jpg"):
                mlflow.log_artifact(str(img_path), artifact_path="val_images")


if __name__ == "__main__":
    multiprocessing.freeze_support()  # For Windows
    main()
