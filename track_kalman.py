import os
import cv2
import json
import numpy as np


def makeKalmanFilter():
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array(
        [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
    )
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
    kf.errorCovPost = np.eye(4, dtype=np.float32)

    return kf


def centerFromBox(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def boxFromCenter(cx, cy, ref_box):
    x1, y1, x2, y2 = ref_box
    w = x2 - x1
    h = y2 - y1
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def trackKalman(
    video_path: str,
    gt_json_path: str,
    output_video_path: str,
    output_json_path: str,
    gt_usage_rate: int,
    kalman_usage_rate: int,
):

    with open(gt_json_path, "r") as f:
        gt = json.load(f)
    frame_keys = sorted(gt.keys(), key=lambda x: int(x))

    cap = cv2.VideoCapture(video_path)
    ret, first_frame = cap.read()
    if not ret:
        raise IOError("Cannot read first frame.")

    H, W = first_frame.shape[:2]
    writer = cv2.VideoWriter(
        output_video_path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H)
    )

    fk = frame_keys[0]
    data0 = gt[fk]

    gt_boxes0 = data0["detection_boxes"]
    classes = data0["detection_classes"]
    ids = data0["detection_ids"]

    num_objects = len(ids)

    kalmans = []
    ref_boxes = []

    for i in range(num_objects):
        box = [float(v) for v in gt_boxes0[i]]
        cx, cy = centerFromBox(box)

        kf = makeKalmanFilter()
        kf.statePost = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)

        kalmans.append(kf)
        ref_boxes.append(box)

    cycle_len = gt_usage_rate + kalman_usage_rate
    frame_index = 0

    visible_in_gt = [True] * num_objects

    output_json = {}

    cap.release()
    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index < len(frame_keys):
            frame_key = frame_keys[frame_index]
        else:
            frame_key = str(frame_index + 1)

        cycle_pos = frame_index % cycle_len

        if cycle_pos == 0:
            visible_in_gt = [True] * num_objects

        current_boxes = []

        if cycle_pos < gt_usage_rate and (frame_key in gt):
            gt_frame = gt[frame_key]
            gt_boxes_list = gt_frame["detection_boxes"]

            for i in range(num_objects):
                if i < len(gt_boxes_list):
                    gt_box = [float(v) for v in gt_boxes_list[i]]
                    cx, cy = centerFromBox(gt_box)

                    measurement = np.array([[cx], [cy]], dtype=np.float32)
                    kalmans[i].predict()
                    kalmans[i].correct(measurement)

                    ref_boxes[i] = gt_box
                    box_to_use = gt_box

                else:
                    visible_in_gt[i] = False
                    continue

                x1, y1, x2, y2 = map(int, map(round, box_to_use))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{classes[i]}({ids[i]})"
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                current_boxes.append(box_to_use)

        else:
            for i in range(num_objects):
                if not visible_in_gt[i]:
                    continue

                kf = kalmans[i]
                pred = kf.predict()
                px, py = float(pred[0]), float(pred[1])

                box_to_use = boxFromCenter(px, py, ref_boxes[i])
                current_boxes.append(box_to_use)

                x1, y1, x2, y2 = map(int, map(round, box_to_use))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                label = f"{classes[i]}({ids[i]})"
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

        active_indices = [i for i in range(num_objects) if visible_in_gt[i]]

        output_json[frame_key] = {
            "detection_boxes": [current_boxes[j] for j in range(len(active_indices))],
            "detection_classes": [classes[i] for i in active_indices],
            "detection_ids": [ids[i] for i in active_indices],
            "detection_scores": [1.0] * len(active_indices),
            "num_detections": len(active_indices),
        }

        writer.write(frame)
        frame_index += 1

    cap.release()
    writer.release()

    with open(output_json_path, "w") as f:
        json.dump(output_json, f, indent=4)

    print("Video:", output_video_path)
    print("JSON:", output_json_path)


def list_videos_in_folder(folder):
    files = sorted(os.listdir(folder))
    vids = [f for f in files if os.path.splitext(f)[1] in (".mp4")]
    return vids


kitti_dir = "../reducto/data/kitti"
gt_dir = "../output_orig"
GT_RATE = 2
KALM_RATE = 2
ot_out_dir = f"../KALM_{GT_RATE}_{KALM_RATE}"
scenes = sorted(
    [d for d in os.listdir(kitti_dir) if os.path.isdir(os.path.join(kitti_dir, d))]
)
if not scenes:
    raise RuntimeError(f"No scene subfolders found in {kitti_dir}")

for scene in scenes:
    scene_path = os.path.join(kitti_dir, scene)
    videos = list_videos_in_folder(scene_path)
    if not videos:
        print(f"Scene {scene} has no video files (skipping).")
        continue
    for video in videos:
        segment_path = os.path.join(scene_path, video)
        gt_json_path = os.path.join(gt_dir, scene, video[:-4] + ".json")
        output_video_path = os.path.join(ot_out_dir, "videos", scene, video)
        os.makedirs(os.path.join(ot_out_dir, "videos", scene), exist_ok=True)
        output_json_path = os.path.join(
            ot_out_dir, "tracks", scene, video[:-4] + ".json"
        )
        os.makedirs(os.path.join(ot_out_dir, "tracks", scene), exist_ok=True)
        try:
            trackKalman(
                video_path=segment_path,
                gt_json_path=gt_json_path,
                output_video_path=output_video_path,
                output_json_path=output_json_path,
                gt_usage_rate=GT_RATE,
                kalman_usage_rate=KALM_RATE,
            )
            print(f"DONE {scene}/{video}")
        except Exception as e:
            print(f"ERROR {scene}/{video}")
