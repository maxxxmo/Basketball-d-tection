from scripts.basketball_detector import BasketBallDetector 
from scripts.detect_camera import detect_camera_cuts, preview_all_camera_cuts_with_context
import json
from scripts.pre_process import track_ball_with_kalman, draw_ball_tracking_on_video
# Detect everything in a video
video_path = "./data/test.mp4"


# detector = BasketBallDetector(model_path="./mlruns/3/2cbbe0f99f9243cda10c8ce9233dca89/artifacts/weights/best.pt")

# detector.process(
#     input_video="./data/test.mp4",
#     output_video="outputs/output2.mp4",
#     output_json="outputs/detections2.json"
# )

# Detect camera changing in a video


# cuts = detect_camera_cuts(
#     video_path,
#     hist_threshold=0.5,
#     downscale=(320,180),
#     frame_skip=2,
#     verbose=True
# )

# output = {"video": video_path, "camera_cuts": cuts}

# with open("./data/camera_cuts.json", "w") as f:
#     json.dump(output, f, indent=2)
    
# print(f"{len(cuts)} changements de caméra détectés")


# Show camera changes 

# preview_all_camera_cuts_with_context(
#     video_path="./data/test.mp4",
#     cuts_json_path="./data/camera_cuts.json",
#     n_before=20,           
#     overlay_alpha=0.3,
#     downscale=(640,360),
#     verbose=True
# )


# Get better results on detection  (work a bit but too long)


# with open("./outputs/detections2.json", "r") as f:
#     detections_json = json.load(f)
# with open("./data/camera_cuts.json", "r") as f:
#     camera_cuts_json = json.load(f)


# improved_json = track_ball_with_kalman(detections_json, camera_cuts_json, max_lost=5)
# improved_json = track_ball_with_kalman(detections_json, camera_cuts_json["camera_cuts"], max_lost=5)
# with open('./outputs/improved.json', 'w') as f:
#     json.dump(improved_json, f)

# draw_ball_tracking_on_video(video_path, './outputs/improved.json', './outputs/improved.mp4')



