import numpy as np
from filterpy.kalman import KalmanFilter
import copy
import cv2
import pandas as pd

def track_ball_with_kalman(detections_json, camera_cuts_json, max_lost=5):
    """
    Tracker balle avec Kalman Filter sur JSON de détections,
    reset à chaque cut caméra, et prédiction si pas détectée.
    
    Params:
    - detections_json : liste de frames avec détections
    - camera_cuts_json : liste de cuts {"frame_id": int, "score": float}
    - max_lost : nombre de frames max sans détection avant reset
    
    Returns:
    - improved_json : copie du JSON de détections avec détection balle améliorée
    """
    
    # Préparer cuts caméra
    camera_cuts = set(cut['frame_id'] for cut in camera_cuts_json)
    
    # Initialiser Kalman Filter pour la balle (position + vitesse)
    kf = KalmanFilter(dim_x=4, dim_z=2)
    dt = 1.0  # écart entre frames, peut adapter selon FPS
    kf.F = np.array([[1, 0, dt, 0],
                     [0, 1, 0, dt],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1]])  # matrice de transition
    kf.H = np.array([[1,0,0,0],
                     [0,1,0,0]])    # matrice observation
    kf.P *= 500.   # incertitude initiale
    kf.R *= 5.     # incertitude mesure
    kf.Q *= 0.01   # bruit processus

    lost_frames = 0
    ball_initialized = False
    
    improved_json = copy.deepcopy(detections_json)
    
    for frame_data in improved_json:
        frame_id = frame_data['frame_id']
        
        # Reset Kalman si cut caméra
        if frame_id in camera_cuts:
            kf.x = np.zeros((4,1))
            lost_frames = 0
            ball_initialized = False
            continue
        
        # Chercher la balle détectée
        ball_dets = [det for det in frame_data['detections'] if det['class'] == 'ball']
        
        if ball_dets:
            # Prendre la première balle détectée
            det = ball_dets[0]
            x1, y1, x2, y2 = det['bbox']
            cx = (x1 + x2)/2
            cy = (y1 + y2)/2
            measurement = np.array([[cx],[cy]])
            
            if not ball_initialized:
                # Initialiser Kalman
                kf.x[:2] = measurement
                kf.x[2:] = 0
                ball_initialized = True
            
            # Correction Kalman
            kf.update(measurement)
            
            # Reset lost frames
            lost_frames = 0
            
            # Mettre à jour bbox pour refléter position corrigée
            w = x2 - x1
            h = y2 - y1
            new_cx, new_cy = kf.x[0,0], kf.x[1,0]
            det['bbox'] = [new_cx - w/2, new_cy - h/2, new_cx + w/2, new_cy + h/2]
            det['predicted'] = False  # pour debug
            
        else:
            # Pas de détection → prédiction Kalman
            if ball_initialized and lost_frames < max_lost:
                kf.predict()
                lost_frames += 1
                new_cx, new_cy = kf.x[0,0], kf.x[1,0]
                
                # Ajouter détection prédite dans JSON
                pred_det = {
                    "frame_id": frame_id,
                    "class": "ball",
                    "confidence": None,
                    "bbox": [new_cx - 10, new_cy - 10, new_cx + 10, new_cy + 10],  # bbox approx
                    "predicted": True
                }
                frame_data['detections'].append(pred_det)
            else:
                # Tracker perdu → rien à ajouter
                ball_initialized = False
                lost_frames = 0
    
    return improved_json


import json
import cv2

def draw_ball_tracking_on_video(video_path, json_path, output_path):
    """
    Prend une vidéo et un JSON contenant les positions de la balle par frame,
    et génère une vidéo avec la bbox de la balle dessinée.

    JSON attendu : sortie de `track_ball_with_kalman`
    Chaque frame doit contenir :
    {
        "frame_id": int,
        "detections": [
            {
                "class": "ball",
                "bbox": [x1, y1, x2, y2],
                "predicted": True/False  # True si position estimée
            },
            ...
        ]
    }
    """
    
    # Charger le JSON
    with open(json_path, "r") as f:
        data_json = json.load(f)
    
    # Convertir en dict pour accès rapide par frame_id
    frames_dict = {frame["frame_id"]: frame for frame in data_json}
    
    # Ouvrir la vidéo
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Impossible d'ouvrir la vidéo.")
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Chercher la balle pour cette frame
        if frame_idx in frames_dict:
            frame_data = frames_dict[frame_idx]
            for det in frame_data["detections"]:
                if det["class"] == "ball":
                    x1, y1, x2, y2 = map(int, det["bbox"])
                    predicted = det.get("predicted", False)
                    
                    color = (0,255,0) if not predicted else (0,0,255)  # vert si réel, rouge si prédit
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"Ball {'pred' if predicted else 'det'}", 
                                (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Écrire la frame
        out.write(frame)
        frame_idx += 1
    
    cap.release()
    out.release()
    print(f"Vidéo sauvegardée dans {output_path}")
