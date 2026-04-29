
import json
from pathlib import Path
import time
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np

class LeRobotEncoder:
    def __init__(self, save_dir='recordings', fps=50):
        self.save_dir = Path(save_dir)
        self.fps = fps
        self.episode_idx = 0
        self.global_frame_idx = 0
        self.frame_buffer = []
        self.episode_metadata = []
        
        (self.save_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        (self.save_dir / "meta" / "episode" / "chunk-000").mkdir(parents=True, exist_ok=True)
        
    def start_episode(self):
        self.frame_buffer = []
        self.t0 = time.time()
    
    def record_step(self, obs, action):
        self.frame_buffer.append({
            # Robot
            "observation.state":            obs["qpos"].astype(np.float32),
            "observation.gripper_state":     obs["gripper_state"].astype(np.float32),
            # Object states
            "observation.cube_pos":         obs["cube_pos"].astype(np.float32),
            "observation.cube_vel":         obs["cube_vel"].astype(np.float32),
            "observation.cyl_pos":          obs["cyl_pos"].astype(np.float32),
            "observation.cyl_vel":          obs["cyl_vel"].astype(np.float32),
            "observation.sph_pos":          obs["sph_pos"].astype(np.float32),
            "observation.sph_vel":          obs["sph_vel"].astype(np.float32),
            # Action
            "action":                        action.astype(np.float32),
            # Bookkeeping
            "timestamp":                     np.float32(time.time() - self.t0),
            "frame_index":                   len(self.frame_buffer),
            "episode_index":                 self.episode_idx,
            "index":                         self.global_frame_idx,
            "next.done":                     False,
        })
        self.global_frame_idx += 1

    def save_episode(self):
        if not self.frame_buffer:
            return
        # mark last frame
        self.frame_buffer[-1]["next.done"] = True
        # build columnar dict
        columns = {k: [] for k in self.frame_buffer[0]}
        for frame in self.frame_buffer:
            for k, v in frame.items():
                columns[k].append(v)
        # convert to pyarrow table
        arrays = {}
        for k, v in columns.items():
            if isinstance(v[0], np.ndarray):
                arrays[k] = pa.array([x.tolist() for x in v], type=pa.list_(pa.float32()))
            elif isinstance(v[0], np.float32):
                arrays[k] = pa.array(v, type=pa.float32())
            elif isinstance(v[0], bool):
                arrays[k] = pa.array(v, type=pa.bool_())
            else:
                arrays[k] = pa.array(v, type=pa.int64())
        path = self.save_dir / "data" / "chunk-000" / f"episode_{self.episode_idx:06d}.parquet"
        pq.write_table(pa.table(arrays), path)
        print(f"Saved episode {self.episode_idx} — {len(self.frame_buffer)} frames")
        self.episode_idx += 1
        self.frame_buffer = []
        
    def save_meta(self):
        info = {
            "codebase_version": "v2.0",
            "robot_type": "franka_panda",
            "fps": self.fps,
            "total_episodes": self.episode_idx,
            "total_frames": self.global_frame_idx,
        }
        with open(self.save_dir / "meta" / "info.json", "w") as f:
            json.dump(info, f, indent=2)
        print(f"Dataset saved: {self.episode_idx} episodes, {self.global_frame_idx}")
        