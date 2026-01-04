import cv2
from tqdm import tqdm
import numpy as np
import json
import numpy as np

# def _compute_h_hist(frame, h_bins=50):
#     """Calcule l'histogramme H pour une frame réduite"""
#     hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
#     hist = cv2.calcHist(
#         [hsv],
#         channels=[0],
#         mask=None,
#         histSize=[h_bins],
#         ranges=[0, 180]
#     )
#     cv2.normalize(hist, hist)
#     return hist

# def detect_camera_cuts(
#     video_path,
#     hist_threshold=0.5,
#     downscale=(320, 180),
#     frame_skip=1,   # 1 = toutes les frames, 2 = une frame sur deux
#     verbose=True
# ):
#     """
#     Détecte les cuts caméra dans une vidéo avec histogramme HSV (H seul)
    
#     Args:
#         video_path (str): chemin vers la vidéo
#         hist_threshold (float): seuil Bhattacharyya pour cut
#         downscale (tuple): taille pour réduire la frame avant histogramme
#         frame_skip (int): sauter frames pour accélérer
#         verbose (bool): afficher tqdm

#     Returns:
#         List[Dict]: [{"frame_id": int, "score": float}, ...]
#     """
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise ValueError(f"Cannot open video: {video_path}")

#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     if total_frames <= 0:
#         iterator = iter(int, 1)  # fallback si frame count inconnu
#     else:
#         iterator = range(total_frames)

#     prev_hist = None
#     frame_id = 0
#     camera_cuts = []

#     it = tqdm(iterator, desc="Detecting camera cuts") if verbose else iterator

#     for _ in it:
#         ret, frame = cap.read()
#         if not ret or frame is None:
#             break

#         # sauter des frames pour accélérer
#         if frame_skip > 1 and frame_id % frame_skip != 0:
#             frame_id += 1
#             continue

#         # downscale pour accélérer
#         frame_small = cv2.resize(frame, downscale)
#         curr_hist = _compute_h_hist(frame_small)

#         if prev_hist is not None:
#             dist = cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA)

#             if dist > hist_threshold:
#                 camera_cuts.append({
#                     "frame_id": frame_id,
#                     "score": float(round(dist, 4))
#                 })

#         prev_hist = curr_hist
#         frame_id += 1

#     cap.release()
#     return camera_cuts

import cv2
import numpy as np
from tqdm import tqdm

def _compute_hs_hist(frame, h_bins=30, s_bins=32):
    """
    Calcule l'histogramme H+S normalisé pour une frame
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [h_bins, s_bins], [0,180,0,256])
    cv2.normalize(hist, hist)
    return hist

def detect_camera_cuts(
    video_path,
    hist_threshold=0.6,
    downscale=(320,180),
    zones=(2,2),
    smooth_window=3,
    frame_skip=1,
    verbose=True
):
    """
    Détecte les cuts caméra dans une vidéo avec H+S, zones et lissage temporel.

    Args:
        video_path (str): chemin vidéo
        hist_threshold (float): seuil Bhattacharyya
        downscale (tuple): taille pour accélérer
        zones (tuple): (zones_y, zones_x) pour découper la frame
        smooth_window (int): nombre de frames pour lissage temporel
        frame_skip (int): sauter des frames pour accélérer
        verbose (bool): barre tqdm

    Returns:
        List[Dict]: [{"frame_id": int, "score": float}, ...]
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    iterator = range(total_frames) if total_frames > 0 else iter(int,1)
    it = tqdm(iterator, desc="Detecting camera cuts") if verbose else iterator

    prev_hist_zones = None
    score_buffer = []
    camera_cuts = []
    frame_id = 0

    for _ in it:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        # sauter des frames pour accélérer
        if frame_skip > 1 and frame_id % frame_skip != 0:
            frame_id += 1
            continue

        # downscale
        frame_small = cv2.resize(frame, downscale)
        h, w = frame_small.shape[:2]
        h_z, w_z = h//zones[0], w//zones[1]

        # histogramme par zone
        curr_hist_zones = []
        for i in range(zones[0]):
            for j in range(zones[1]):
                patch = frame_small[i*h_z:(i+1)*h_z, j*w_z:(j+1)*w_z]
                curr_hist_zones.append(_compute_hs_hist(patch))

        # comparaison avec la frame précédente
        if prev_hist_zones is not None:
            dists = [cv2.compareHist(prev, curr, cv2.HISTCMP_BHATTACHARYYA)
                     for prev, curr in zip(prev_hist_zones, curr_hist_zones)]
            mean_dist = np.mean(dists)
        else:
            mean_dist = 0.0

        # ajouter au buffer pour lissage
        score_buffer.append(mean_dist)
        if len(score_buffer) > smooth_window:
            score_buffer.pop(0)

        # score lissé
        smooth_score = np.mean(score_buffer)

        if smooth_score > hist_threshold:
            camera_cuts.append({"frame_id": frame_id, "score": float(round(smooth_score,4))})

        prev_hist_zones = curr_hist_zones
        frame_id += 1

    cap.release()
    return camera_cuts




# def preview_all_camera_cuts_with_context(
#     video_path: str,
#     cuts_json_path: str,
#     n_before: int = 5,
#     overlay_alpha: float = 0.3,
#     downscale=(640, 360),
#     verbose=True
# ):
#     """
#     Prévisualise tous les cuts caméra avec n frames avant chaque cut.
#     Les frames avant le cut n'ont pas de filtre rouge.

#     Args:
#         video_path (str): chemin vers la vidéo
#         cuts_json_path (str): chemin vers le JSON contenant "camera_cuts"
#         n_before (int): nombre de frames à afficher avant chaque cut
#         overlay_alpha (float): opacité rouge pour la frame de cut
#         downscale (tuple): taille pour accélérer l'affichage
#         verbose (bool): afficher tqdm
#     """

#     # Charger le JSON
#     with open(cuts_json_path, "r") as f:
#         data = json.load(f)

#     cut_frames = [cut["frame_id"] for cut in data.get("camera_cuts", [])]

#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise ValueError(f"Cannot open video: {video_path}")

#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

#     for frame_id in tqdm(cut_frames, desc="Preview all cuts") if verbose else cut_frames:

#         # calculer les frames avant le cut
#         start_frame = max(frame_id - n_before, 0)

#         for f_id in range(start_frame, frame_id + 1):
#             cap.set(cv2.CAP_PROP_POS_FRAMES, f_id)
#             ret, frame = cap.read()
#             if not ret or frame is None:
#                 continue

#             # Downscale
#             if downscale:
#                 frame = cv2.resize(frame, downscale, interpolation=cv2.INTER_LINEAR)

#             # overlay rouge uniquement sur la frame du cut
#             if f_id == frame_id:
#                 overlay = cv2.addWeighted(np.full_like(frame, (0,0,255)), overlay_alpha, frame, 1-overlay_alpha, 0)
#                 display_frame = overlay
#             else:
#                 display_frame = frame

#             cv2.imshow("Cut Preview", display_frame)
#             key = cv2.waitKey(100)  # 200 ms par frame
#             if key == 27:  # ESC pour quitter
#                 cap.release()
#                 cv2.destroyAllWindows()
#                 return

#     cap.release()
#     cv2.destroyAllWindows()
import cv2
import json
import numpy as np
from tqdm import tqdm

def preview_all_camera_cuts_with_context(video_path: str,
                                         cuts_json_path: str,
                                         n_before: int = 5,
                                         overlay_alpha: float = 0.3,
                                         downscale=(640, 360),
                                         verbose=True):
    """
    Prévisualise tous les cuts caméra avec n frames avant chaque cut.
    Les frames avant le cut n'ont pas de filtre rouge.
    Lecture en séquence pour éviter les répétitions et accélérer.

    Args:
        video_path (str): chemin vers la vidéo
        cuts_json_path (str): chemin vers le JSON contenant "camera_cuts"
        n_before (int): nombre de frames à afficher avant chaque cut
        overlay_alpha (float): opacité rouge pour la frame de cut
        downscale (tuple): taille pour accélérer l'affichage
        verbose (bool): afficher tqdm
    """

    # Charger le JSON
    with open(cuts_json_path, "r") as f:
        data = json.load(f)

    cut_frames = [cut["frame_id"] for cut in data.get("camera_cuts", [])]
    cut_frames = sorted(cut_frames)  # s'assurer que c'est trié

    # Calculer toutes les frames à afficher (n_before + cut)
    frames_to_show = set()
    frame_to_overlay = set()
    for cut in cut_frames:
        start = max(cut - n_before, 0)
        frames_to_show.update(range(start, cut + 1))
        frame_to_overlay.add(cut)

    # Lecture vidéo en séquence
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_id = 0

    # barre tqdm
    iterator = range(total_frames) if total_frames > 0 else iter(int,1)
    it = tqdm(iterator, desc="Preview all cuts") if verbose else iterator

    for frame_id in it:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if frame_id not in frames_to_show:
            continue

        # Downscale pour accélérer
        if downscale:
            frame = cv2.resize(frame, downscale, interpolation=cv2.INTER_LINEAR)

        # overlay rouge uniquement sur la frame du cut
        if frame_id in frame_to_overlay:
            overlay = cv2.addWeighted(np.full_like(frame, (0,0,255)),
                                      overlay_alpha, frame, 1-overlay_alpha, 0)
            display_frame = overlay
        else:
            display_frame = frame

        cv2.imshow("Cut Preview", display_frame)
        key = cv2.waitKey(100)  # 100 ms par frame
        if key == 27:  # ESC pour quitter
            break

    cap.release()
    cv2.destroyAllWindows()



