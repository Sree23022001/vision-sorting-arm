"""6-joint arm model and inverse kinematics (MuJoCo)."""
import mujoco
import numpy as np

XML = """
<mujoco model="teleop_arm">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint damping="8" armature="0.1"/>
    <geom contype="0" conaffinity="0" rgba="0.75 0.77 0.8 1"/>
  </default>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <light pos="0.3 -0.6 1.6" dir="-0.2 0.3 -1"/>
    <geom name="table" type="box" size="0.6 0.6 0.02" pos="0.3 0 -0.02" rgba="0.45 0.35 0.25 1"/>
    <site name="zone_small" type="box" size="0.07 0.07 0.001" pos="0.3 0.27 0.001" rgba="0.1 0.6 0.9 1"/>
    <site name="zone_large" type="box" size="0.07 0.07 0.001" pos="0.48 0.27 0.001" rgba="0.2 0.7 0.3 1"/>
    <camera name="top" pos="0.42 -0.12 1.1" fovy="40"/>
    <camera name="front" pos="1.25 -0.55 0.8" xyaxes="0.45 0.89 0 -0.45 0.23 0.86"/>
    <body name="base" pos="0 0 0.05">
      <geom type="cylinder" size="0.07 0.05" rgba="0.2 0.2 0.25 1"/>
      <body pos="0 0 0.1" gravcomp="1">
        <joint name="j1" axis="0 0 1" range="-2.9 2.9"/>
        <geom type="cylinder" size="0.05 0.05"/>
        <body pos="0 0 0.05" gravcomp="1">
          <joint name="j2" axis="0 1 0" range="-1.8 1.8"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.36" size="0.035"/>
          <body pos="0 0 0.36" gravcomp="1">
            <joint name="j3" axis="0 1 0" range="-0.2 2.7"/>
            <geom type="capsule" fromto="0 0 0 0.34 0 0" size="0.03"/>
            <body pos="0.34 0 0" gravcomp="1">
              <joint name="j4" axis="1 0 0" range="-2.9 2.9"/>
              <geom type="capsule" fromto="0 0 0 0.06 0 0" size="0.025"/>
              <body pos="0.06 0 0" gravcomp="1">
                <joint name="j5" axis="0 1 0" range="-2.0 2.0"/>
                <geom type="sphere" size="0.028"/>
                <body pos="0 0 -0.05" gravcomp="1">
                  <joint name="j6" axis="0 0 1" range="-2.9 2.9"/>
                  <geom type="cylinder" size="0.018 0.03" rgba="0.15 0.3 0.8 1"/>
                  <site name="tool" pos="0 0 -0.035" size="0.008" rgba="1 0.2 0.2 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
{blocks}
  </worldbody>
  <actuator>
    <position joint="j1" kp="300" kv="40"/><position joint="j2" kp="300" kv="40"/>
    <position joint="j3" kp="300" kv="40"/><position joint="j4" kp="100" kv="10"/>
    <position joint="j5" kp="100" kv="10"/><position joint="j6" kp="50" kv="5"/>
  </actuator>
</mujoco>
"""

HOME = np.array([0.0, 0.35, 0.25, 0.0, -0.6, 0.0])
PARK = np.array([2.4, 0.0, 0.3, 0.0, -0.3, 0.0])  # out of the camera's view


def solve_ik(model, start, goal, site):
    """Damped least squares: tool at goal, pointing down."""
    d = mujoco.MjData(model)
    d.qpos[:] = start
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(20):
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        axis = d.site_xmat[site].reshape(3, 3)[:, 2]
        err = np.concatenate([goal - d.site_xpos[site], 0.3 * np.cross(axis, [0, 0, 1])])
        err *= min(1.0, 0.08 / (np.linalg.norm(err) + 1e-9))
        mujoco.mj_jacSite(model, d, jp, jr, site)
        j = np.vstack([jp, 0.3 * jr])
        d.qpos[:] += j.T @ np.linalg.solve(j @ j.T + 1e-3 * np.eye(6), err)
        d.qpos[:] = np.clip(d.qpos, model.jnt_range[:, 0], model.jnt_range[:, 1])
    return d.qpos.copy()
