# Franka teleoperation and demonstration recorder

Drive a simulated Franka Panda arm from the keyboard in MuJoCo and record each session for imitation learning. Made as an entry project in the ARC Lab at UC San Diego.

## Run it

```bash
pip install mujoco numpy pynput pyarrow
python main.py
```

Press Enter in the terminal to start recording an episode, then control the arm from the viewer.

## Controls

Hold the **left Ctrl** key while pressing:

| Keys | Moves |
| --- | --- |
| Q / A | Joint 1 |
| W / S | Joint 2 |
| E / D | Joint 3 |
| R / F | Joint 4 |
| T / G | Joint 5 |
| Y / H | Joint 6 |
| U / J | Joint 7 |
| I / K | Gripper |

Press **P** to save the episode and **Esc** to quit.

## What gets recorded

Each episode is saved to `recordings/` as a Parquet file laid out in the LeRobot style. Every step stores the arm's joint positions, the gripper, the position and speed of the cube, cylinder and ball, and the command that was sent.

## Files

| File | What it does |
| --- | --- |
| `main.py` | The recording loop |
| `load_env.py` | Loads the scene and reads the robot's state |
| `keyboard_teleop.py` | Turns key presses into joint targets |
| `LeRobotRecorder.py` | Writes episodes and their metadata |
| `scene.xml` | Table, arm and objects |

The Panda model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Its license is in `assets/franka_emika_panda/`.
