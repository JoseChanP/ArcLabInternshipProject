import mujoco
import mujoco.viewer
import numpy as np

class Env:
    def __init__(self, xml_path):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data  = mujoco.MjData(self.model)
        self.block_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "block"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cylinder"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "sphere"),
        ]

    def step(self):
        mujoco.mj_step(self.model, self.data)

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def get_observations(self):
            return {
            "gripper_state": self.data.ctrl[-1:].copy().astype(np.float32),
            "qpos":     self.data.qpos[:9].copy().astype(np.float32),
            "cube_pos": self.data.xpos[self.block_ids[0]].copy().astype(np.float32),
            "cube_vel": self.data.cvel[self.block_ids[0]][:3].copy().astype(np.float32),
            "cyl_pos": self.data.xpos[self.block_ids[1]].copy().astype(np.float32),
            "cyl_vel": self.data.cvel[self.block_ids[1]][:3].copy().astype(np.float32),
            "sph_pos": self.data.xpos[self.block_ids[2]].copy().astype(np.float32),
            "sph_vel": self.data.cvel[self.block_ids[2]][:3].copy().astype(np.float32),
            }
    
        
    def launch_viewer(self):
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
    
        
    def close_viewer(self):
        if self.viewer:
            self.viewer.close()