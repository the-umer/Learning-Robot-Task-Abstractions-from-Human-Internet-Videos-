"""
Pour Simulation - v5
Root cause fix:
  - childFramePosition=[0,0,+0.09] anchors constraint at bottle body centre
    so bottle hangs neck-UP when lifted
  - Gripper approaches from side offset so fingers wrap around body, not cap
  - Pour tilts correctly over glass
"""

import pybullet as p
import pybullet_data
import time
import numpy as np
import math

# ─────────────────────────────────────────
# CONNECT & SETUP
# ─────────────────────────────────────────
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

p.setPhysicsEngineParameter(
    fixedTimeStep=1/240,
    numSolverIterations=200,
    numSubSteps=2
)

p.resetDebugVisualizerCamera(
    cameraDistance=1.4,
    cameraYaw=50,
    cameraPitch=-20,
    cameraTargetPosition=[0.5, 0.0, 0.25]
)

# ─────────────────────────────────────────
# LOAD WORLD & ROBOT
# ─────────────────────────────────────────
plane = p.loadURDF("plane.urdf")
p.changeDynamics(plane, -1, lateralFriction=1.0)

robot = p.loadURDF("franka_panda/panda.urdf", basePosition=[0,0,0], useFixedBase=True)

ARM_JOINTS   = list(range(7))
END_EFFECTOR = 11

# Safe upright home pose
HOME_POSE = [0, -0.4, 0, -2.0, 0, 1.8, 0.785]

def reset_to_home():
    for i, ji in enumerate(ARM_JOINTS):
        p.resetJointState(robot, ji, HOME_POSE[i])
    p.resetJointState(robot, 9,  0.04)
    p.resetJointState(robot, 10, 0.04)

reset_to_home()

# ─────────────────────────────────────────
# LOAD OBJECTS
# ─────────────────────────────────────────
BOTTLE_START = [0.55,  0.05, 0.0]
GLASS_POS    = [0.55, -0.22, 0.0]

bottle = p.loadURDF("assets/bottle.urdf",
                    basePosition=BOTTLE_START,
                    baseOrientation=p.getQuaternionFromEuler([0, 0, 0]))

glass  = p.loadURDF("assets/glass.urdf",
                    basePosition=GLASS_POS,
                    baseOrientation=p.getQuaternionFromEuler([0, 0, 0]))

p.changeDynamics(bottle, -1, mass=0.3, lateralFriction=3.5,
                 linearDamping=0.6, angularDamping=0.6)
p.changeDynamics(glass,  -1, mass=1.5, lateralFriction=2.0,
                 linearDamping=0.5, angularDamping=0.5)

# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
def step(n=1):
    for _ in range(n):
        p.stepSimulation()
        time.sleep(1/240)

LL = [-2.9, -1.76, -2.9, -3.07, -2.9, -0.02, -2.9]
UL = [ 2.9,  1.76,  2.9,  0.07,  2.9,  3.75,  2.9]
JR = [u - l for u, l in zip(UL, LL)]

GRIP_DOWN = p.getQuaternionFromEuler([math.pi, 0, 0])

def solve_ik(pos, orn):
    return p.calculateInverseKinematics(
        robot, END_EFFECTOR, pos, orn,
        lowerLimits=LL, upperLimits=UL,
        jointRanges=JR, restPoses=HOME_POSE,
        maxNumIterations=300, residualThreshold=1e-5
    )

def move_ee(target_pos, target_orn=None, steps=80, force=180):
    if target_orn is None:
        target_orn = GRIP_DOWN
    current = list(p.getLinkState(robot, END_EFFECTOR)[0])
    for s in range(steps):
        alpha = (s + 1) / steps
        pos = [current[i] + (target_pos[i] - current[i]) * alpha for i in range(3)]
        jpos = solve_ik(pos, target_orn)
        for idx, ji in enumerate(ARM_JOINTS):
            p.setJointMotorControl2(robot, ji, p.POSITION_CONTROL,
                                    jpos[idx], force=force)
        step()

def open_gripper(steps=60):
    for _ in range(steps):
        p.setJointMotorControl2(robot, 9,  p.POSITION_CONTROL, 0.04, force=60)
        p.setJointMotorControl2(robot, 10, p.POSITION_CONTROL, 0.04, force=60)
        step()

def close_gripper(steps=80):
    for _ in range(steps):
        p.setJointMotorControl2(robot, 9,  p.POSITION_CONTROL, 0.012, force=120)
        p.setJointMotorControl2(robot, 10, p.POSITION_CONTROL, 0.012, force=120)
        step()

def return_home(steps=120):
    current = [p.getJointState(robot, j)[0] for j in ARM_JOINTS]
    for s in range(steps):
        alpha = (s + 1) / steps
        for idx, ji in enumerate(ARM_JOINTS):
            t = current[idx] + (HOME_POSE[idx] - current[idx]) * alpha
            p.setJointMotorControl2(robot, ji, p.POSITION_CONTROL, t, force=180)
        step()

# ─────────────────────────────────────────
# SETTLE
# ─────────────────────────────────────────
print("Settling...")
step(300)

constraint_id = None
water_drops   = []
end_effector = 11

# ═══════════════════════════════════════════════════════
# STEP 1 — PICK
# ═══════════════════════════════════════════════════════
def pick():
    global constraint_id
    print("\n[1/3] PICKING bottle...")

    b_pos, _ = p.getBasePositionAndOrientation(bottle)
    bx, by, bz = b_pos

    # ── Bottle geometry (from bottle.urdf) ──────────────────
    # base at bz=0, body centre at bz+0.09, neck top at bz+0.23
    BODY_CENTRE_Z = bz + 0.09   # where fingers should wrap around

    # ── Step 1: go high above bottle, gripper open ──────────
    move_ee([bx, by, bz + 0.50], GRIP_DOWN, steps=100)
    open_gripper()

    # ── Step 2: come straight down to body centre height ────
    # EE link 11 on the Panda sits ~0.105m above the fingertip midpoint.
    # So to put FINGERS at BODY_CENTRE_Z, place EE at BODY_CENTRE_Z + 0.105
    EE_OFFSET = 0.105
    ee_target_z = BODY_CENTRE_Z + EE_OFFSET   # ≈ bz + 0.195

    move_ee([bx, by, bz + 0.40], GRIP_DOWN, steps=60)   # intermediate
    move_ee([bx, by, ee_target_z], GRIP_DOWN, steps=80)  # fingers at body centre
    step(40)

    # ── Step 3: close gripper ────────────────────────────────
    close_gripper()

    # ── Step 4: create constraint ────────────────────────────
    # parentFramePosition = [0,0,0]   → attach at EE origin
    # childFramePosition  = [0,0,+0.09] → the point on the BOTTLE
    #   that aligns with the EE is at bottle_local z=+0.09 (body centre).
    #   This means bottle base hangs BELOW and neck stays ABOVE. ✓
    constraint_id = p.createConstraint(
    parentBodyUniqueId=robot,
    parentLinkIndex=end_effector,
    childBodyUniqueId=bottle,
    childLinkIndex=-1,
    jointType=p.JOINT_FIXED,
    jointAxis=[0,0,0],

    # gripper frame
    parentFramePosition=[0, 0, 0.08],

    # bottle attach point
    childFramePosition=[0, 0, -0.12],

    # 🔥 IMPORTANT ROTATION FIX
    childFrameOrientation=p.getQuaternionFromEuler([1.57, 0, 0])
)
    p.changeConstraint(constraint_id, maxForce=500)

    # ── Step 5: LIFT — neck must stay UP ─────────────────────
    move_ee([bx, by, bz + 0.55], GRIP_DOWN, steps=100)

    # Verify bottle orientation
    _, b_orn = p.getBasePositionAndOrientation(bottle)
    euler = p.getEulerFromQuaternion(b_orn)
    print(f"   Bottle euler after lift: {[round(math.degrees(e),1) for e in euler]} deg")
    print("   ✓ Bottle picked — neck should be pointing UP")


# ═══════════════════════════════════════════════════════
# STEP 2 — POUR
# ═══════════════════════════════════════════════════════
def pour():
    global water_drops
    print("\n[2/3] POURING...")

    g_pos, _ = p.getBasePositionAndOrientation(glass)
    gx, gy, gz = g_pos

    # Glass opening top ≈ gz + 0.11
    # Position EE so bottle neck hovers ~5cm above glass opening
    # Neck is 0.14m above body centre (0.23 - 0.09)
    # So: EE_z = glass_top + 0.05 + 0.14(neck above EE) + EE_OFFSET(0.105)
    hover_z = gz + 0.11 + 0.05 + 0.14 + 0.105   # ≈ gz + 0.415

    # Move over glass upright
    move_ee([gx, gy, gz + 0.60], GRIP_DOWN, steps=100)
    move_ee([gx, gy, hover_z],   GRIP_DOWN, steps=80)
    step(40)

    print("   Tilting...")

    # Tilt to 2.5 rad so neck points well into the glass
    tilt_steps = 100
    for i, angle in enumerate(np.linspace(0, 2.5, tilt_steps)):
        orn = p.getQuaternionFromEuler([math.pi - angle, 0, 0])

        # Small horizontal shift so neck tracks over glass mouth as we tilt
        x_shift = math.sin(angle) * 0.05
        pos = [gx - x_shift, gy, hover_z]

        jpos = solve_ik(pos, orn)
        for idx, ji in enumerate(ARM_JOINTS):
            p.setJointMotorControl2(robot, ji, p.POSITION_CONTROL,
                                    jpos[idx], force=180)
        step()

        # Water from neck when sufficiently tilted (>1.7 rad ≈ 97°)
        if angle > 1.7 and i % 4 == 0:
            # Neck local offset [0,0,+0.14] rotated by tilt
            neck_local_z = 0.14
            nx = gx - x_shift - math.sin(angle) * neck_local_z
            ny = gy + np.random.uniform(-0.015, 0.015)
            nz = hover_z + math.cos(angle) * neck_local_z

            drop = p.loadURDF("sphere_small.urdf", [nx, ny, nz],
                              globalScaling=0.022)
            p.changeDynamics(drop, -1, mass=0.003, linearDamping=0.04)
            p.changeVisualShape(drop, -1, rgbaColor=[0.1, 0.5, 1.0, 0.9])
            water_drops.append(drop)

    print(f"   ✓ {len(water_drops)} drops poured!")
    step(100)

    # Return upright
    print("   Returning upright...")
    for angle in np.linspace(2.5, 0, 70):
        orn = p.getQuaternionFromEuler([math.pi - angle, 0, 0])
        x_shift = math.sin(angle) * 0.05
        jpos = solve_ik([gx - x_shift, gy, hover_z], orn)
        for idx, ji in enumerate(ARM_JOINTS):
            p.setJointMotorControl2(robot, ji, p.POSITION_CONTROL,
                                    jpos[idx], force=180)
        step()

    move_ee([gx, gy, gz + 0.60], GRIP_DOWN, steps=60)


# ═══════════════════════════════════════════════════════
# STEP 3 — PLACE
# ═══════════════════════════════════════════════════════
def place():
    global constraint_id
    print("\n[3/3] PLACING bottle back...")

    bx, by = BOTTLE_START[0], BOTTLE_START[1]

    move_ee([bx, by, 0.55], GRIP_DOWN, steps=100)

    # Lower until bottle base touches ground:
    # fingers at body centre (EE_OFFSET=0.105 above fingers),
    # body centre is 0.09 above bottle base,
    # so EE z = ground + 0.09 + 0.105 = 0.195
    move_ee([bx, by, 0.195], GRIP_DOWN, steps=80)

    if constraint_id is not None:
        p.removeConstraint(constraint_id)
        constraint_id = None

    open_gripper()
    step(80)

    move_ee([bx, by, 0.50], GRIP_DOWN, steps=60)
    return_home()
    print("   ✓ Done!")


# ─────────────────────────────────────────
# RUN
# ─────────────────────────────────────────
time.sleep(1)
pick()
pour()
place()

print(f"\n========== COMPLETE — {len(water_drops)} drops poured ==========")
while True:
    step()