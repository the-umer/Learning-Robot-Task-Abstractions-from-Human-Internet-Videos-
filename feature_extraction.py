import cv2
import mediapipe as mp
import numpy as np
import os

mp_hands = mp.solutions.hands

# ---------------- EXTRACT KEYPOINTS ----------------
def extract_keypoints(image, hands):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    keypoints = []

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            for lm in hand.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])
    else:
        # If no hand detected → fill zeros
        keypoints = [0] * 63   # 21 landmarks × 3 (x,y,z)

    return keypoints


# ---------------- PROCESS ALL FRAMES ----------------
def process_frames(frame_dir):
    data = []

    # sort frames properly (IMPORTANT)
    filenames = sorted(os.listdir(frame_dir), key=lambda x: int(x.split('_')[1].split('.')[0]))

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    ) as hands:

        for file in filenames:
            path = os.path.join(frame_dir, file)
            img = cv2.imread(path)

            if img is None:
                continue

            keypoints = extract_keypoints(img, hands)
            data.append((file, keypoints))

    return data