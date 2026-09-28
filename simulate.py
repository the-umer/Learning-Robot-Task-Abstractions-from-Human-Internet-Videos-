import sys
import os
sys.path.append(os.path.dirname(__file__))

import pybullet as p
import pybullet_data
import time
import numpy as np
import tensorflow as tf
from collections import Counter

from feature_extraction import process_frames

# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model(
    "models/action_model.keras",
    compile=False
)

labels = np.load("models/labels.npy")

# ---------------- PREDICT ACTIONS ----------------
features = process_frames("data/frames")

feature_dict = {f: kp for f, kp in features}

frames = sorted(
    feature_dict.keys(),
    key=lambda x: int(x.split('_')[1].split('.')[0])
)

sequence = []
seq_length = 10
predictions = []

for frame in frames:

    sequence.append(feature_dict[frame])

    if len(sequence) == seq_length:

        seq = np.array(sequence).reshape(1, seq_length, -1)

        pred = model.predict(seq, verbose=0)

        action = labels[np.argmax(pred)]

        predictions.append(action)

        sequence.pop(0)

# ---------------- SMOOTH PREDICTIONS ----------------
window = 5
smoothed = []

for i in range(len(predictions)):

    start = max(0, i-window)
    end = min(len(predictions), i+window)

    chunk = predictions[start:end]

    most_common = Counter(chunk).most_common(1)[0][0]

    smoothed.append(most_common)

# remove duplicates
final_actions = []

for act in smoothed:
    if not final_actions or act != final_actions[-1]:
        final_actions.append(act)

print("\nFINAL PREDICTED ACTIONS:")
print(final_actions)

# ---------------- CONNECT PYBULLET ----------------
p.connect(p.GUI)

p.setAdditionalSearchPath(pybullet_data.getDataPath())

p.setGravity(0, 0, -9.8)

# ---------------- CAMERA ----------------
p.resetDebugVisualizerCamera(
    cameraDistance=1.8,
    cameraYaw=50,
    cameraPitch=-35,
    cameraTargetPosition=[0.7, 0, 0.3]
)

# ---------------- WORLD ----------------
plane = p.loadURDF("plane.urdf")

robot = p.loadURDF(
    "franka_panda/panda.urdf",
    [0, 0, 0],
    useFixedBase=True
)

end_effector = 11

constraint_id = None

# ---------------- OBJECTS ----------------
def load_object_safe(path, fallback, pos, scale):

    if os.path.exists(path):
        try:
            return p.loadURDF(
                path,
                pos,
                globalScaling=scale
            )
        except:
            pass

    return p.loadURDF(
        fallback,
        pos
    )

bottle = load_object_safe(
    "assets/bottle.urdf",
    "duck_vhacd.urdf",
    [0.6, 0, 0.1],
    0.02
)

glass = load_object_safe(
    "assets/glass.urdf",
    "tray/traybox.urdf",
    [1.0, 0, 0.0],
    0.02
)

# ---------------- HELP ----------------
def step():
    p.stepSimulation()
    time.sleep(1/240)

def move_ee(pos):

    joint_positions = p.calculateInverseKinematics(
        robot,
        end_effector,
        pos
    )

    for _ in range(150):

        for i in range(7):

            p.setJointMotorControl2(
                robot,
                i,
                p.POSITION_CONTROL,
                joint_positions[i]
            )

        step()

def open_gripper():

    p.setJointMotorControl2(robot, 9, p.POSITION_CONTROL, 0.04)
    p.setJointMotorControl2(robot, 10, p.POSITION_CONTROL, 0.04)

    for _ in range(80):
        step()

def close_gripper():

    p.setJointMotorControl2(robot, 9, p.POSITION_CONTROL, 0.0)
    p.setJointMotorControl2(robot, 10, p.POSITION_CONTROL, 0.0)

    for _ in range(80):
        step()

# ---------------- PRIMITIVES ----------------
def pick():

    global constraint_id

    print("EXECUTING PICK")

    move_ee([0.6, 0, 0.4])

    open_gripper()

    move_ee([0.6, 0, 0.15])

    close_gripper()

    constraint_id = p.createConstraint(
        robot,
        end_effector,
        bottle,
        -1,
        p.JOINT_FIXED,
        [0,0,0],
        [0,0,0],
        [0,0,0]
    )

    move_ee([0.6, 0, 0.5])

def tilt():

    print("EXECUTING TILT")

    move_ee([0.9, 0, 0.5])

def pour():

    print("EXECUTING POUR")

    for i in range(25):

        x = 1.0 + np.random.uniform(-0.02, 0.02)
        y = np.random.uniform(-0.02, 0.02)

        p.loadURDF(
            "sphere_small.urdf",
            [x, y, 0.4],
            globalScaling=0.2
        )

        for _ in range(5):
            step()

def place():

    global constraint_id

    print("EXECUTING PLACE")

    move_ee([0.6, 0, 0.15])

    if constraint_id is not None:

        p.removeConstraint(constraint_id)

        constraint_id = None

    open_gripper()

    move_ee([0.6, 0, 0.5])

# ---------------- EXECUTION ----------------
time.sleep(2)

for action in final_actions:

    if action == "pick":
        pick()

    elif action == "tilt":
        tilt()

    elif action == "pour":
        pour()

    elif action == "place":
        place()

print("\nDONE")

while True:
    step()