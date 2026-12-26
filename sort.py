"""Look, pick and sort: small blocks go to the blue zone, large blocks to the green zone.

    python sort.py --trials 50          # print results
    python sort.py --trials 1 --video sort.mp4
"""
import argparse

import cv2
import mujoco
import numpy as np

from arm import HOME, PARK, XML, solve_ik
from vision import detect

HALF = {"small": 0.022, "large": 0.034}
ZONE_SLOTS = {"small": (0.3, 0.27), "large": (0.48, 0.27)}


def make_blocks(rng, n=4):
    blocks = []
    while len(blocks) < n:
        size = ["small", "large"][rng.integers(2)]
        xy = np.array([rng.uniform(0.32, 0.52), rng.uniform(-0.28, -0.02)])
        if all(np.linalg.norm(xy - b["xy"]) > 0.11 for b in blocks):
            blocks.append({"size": size, "xy": xy, "yaw": rng.uniform(0, 1.57)})
    return blocks


class Cell:
    def __init__(self, blocks):
        xml = "".join(
            f'<body name="b{i}" mocap="true" pos="{b["xy"][0]} {b["xy"][1]} {HALF[b["size"]]}" '
            f'euler="0 0 {b["yaw"]}"><geom type="box" size="{HALF[b["size"]]} '
            f'{HALF[b["size"]]} {HALF[b["size"]]}" rgba="0.9 0.5 0.1 1"/></body>'
            for i, b in enumerate(blocks))
        self.model = mujoco.MjModel.from_xml_string(XML.format(blocks=xml))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = PARK
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(self.model, 480, 640)
        self.tool = self.model.site("tool").id
        self.held = None
        self.frames = None

    def depth(self):
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera="top")
        out = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return out

    def move_joints(self, goal, steps=30):
        start = self.data.qpos.copy()
        for k in range(1, steps + 1):
            self.data.qpos[:] = start + (goal - start) * k / steps
            mujoco.mj_forward(self.model, self.data)
            if self.held is not None:
                i, drop = self.held
                self.data.mocap_pos[i] = self.data.site_xpos[self.tool] - [0, 0, drop]
                mujoco.mj_forward(self.model, self.data)
            if self.frames is not None and k % 3 == 0:
                self.renderer.update_scene(self.data, camera="front")
                self.frames.append(self.renderer.render()[:, :, ::-1].copy())

    def move_tool(self, xyz):
        self.move_joints(solve_ik(self.model, self.data.qpos, np.array(xyz), self.tool))

    def suction_on(self):
        """Grab the block whose top face is within 2.5 cm of the tool; False if none."""
        tool = self.data.site_xpos[self.tool]
        for i in range(self.model.nmocap):
            half = self.model.geom_size[self.model.body(f"b{i}").geomadr[0]][2]
            offset = tool - (self.data.mocap_pos[i] + [0, 0, half])
            if np.linalg.norm(offset) < 0.025:
                self.held = (i, half)
                return True
        return False


def run_trial(seed, frames=None):
    rng = np.random.default_rng(seed)
    blocks = make_blocks(rng)
    cell = Cell(blocks)
    cell.frames = frames
    depth = cell.depth()
    seen = detect(depth + rng.normal(0, 0.002, depth.shape))  # 2 mm sensor noise
    result = {"blocks": len(blocks), "sorted": 0, "errors_mm": []}
    placed = {"small": 0, "large": 0}
    for obj in seen:
        truth = min(range(len(blocks)), key=lambda i: np.linalg.norm(obj["xy"] - blocks[i]["xy"]))
        result["errors_mm"].append(1000 * np.linalg.norm(obj["xy"] - blocks[truth]["xy"]))
        x, y, top = *obj["xy"], obj["height"]
        cell.move_tool([x, y, 0.18])
        cell.move_tool([x, y, top + 0.004])
        if not cell.suction_on():
            continue
        cell.move_tool([x, y, 0.2])
        zx, zy = ZONE_SLOTS[obj["size"]]
        zx += (-0.035, 0.035)[placed[obj["size"]] % 2]
        zy += (-0.035, 0.035)[placed[obj["size"]] // 2 % 2]
        cell.move_tool([zx, zy, 0.2])
        cell.move_tool([zx, zy, top + 0.006])
        i, half = cell.held
        cell.held = None
        cell.data.mocap_pos[i][2] = half
        mujoco.mj_forward(cell.model, cell.data)
        cell.move_tool([zx, zy, 0.2])
        placed[obj["size"]] += 1
        in_zone = np.all(np.abs(cell.data.mocap_pos[i][:2] - ZONE_SLOTS[blocks[i]["size"]]) < 0.07)
        result["sorted"] += bool(in_zone)
    cell.move_joints(HOME)
    cell.renderer.close()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--video")
    a = p.parse_args()
    frames = [] if a.video else None
    results = [run_trial(seed, frames) for seed in range(a.trials)]
    total = sum(r["blocks"] for r in results)
    done = sum(r["sorted"] for r in results)
    err = np.concatenate([r["errors_mm"] for r in results])
    print(f"{a.trials} trials, {total} blocks, correctly sorted {done} ({100 * done / total:.1f}%)")
    print(f"position error: mean {err.mean():.1f} mm, max {err.max():.1f} mm")
    if a.video:
        out = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
        for f in frames:
            out.write(f)
        out.release()


if __name__ == "__main__":
    main()
