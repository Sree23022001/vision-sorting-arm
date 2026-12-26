# Vision-Guided Sorting with a Simulated Robot Arm

An overhead depth camera finds blocks on a table, a 6-joint arm (MuJoCo) picks them up and
sorts them by size.

    pip install -r requirements.txt
    python sort.py --trials 50
    python sort.py --trials 1 --video sort.mp4
    pytest

On a Linux machine without a display, set `MUJOCO_GL=egl`.

Result (50 seeded trials): 200 blocks, correctly sorted 200 (100.0%), position error: mean 0.3 mm, max 0.6 mm.

Limits: simulation only, two block sizes, blocks do not touch, 2 mm simulated depth noise,
suction and arm motion are kinematic (no contact physics).
