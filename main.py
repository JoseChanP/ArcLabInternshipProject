import mujoco
import time
from load_env import Env
from keyboard_teleop import KeyboardTeleop
from LeRobotRecorder import LeRobotEncoder
def main():
    env = Env("scene.xml")
    teleop = KeyboardTeleop(env)
    recorder = LeRobotEncoder()
    print("launching viewer...")
    env.launch_viewer()
    print("Viewer launched. Use Ctrl + (Q,W,E,R,T,A,S,D,F,G,H) to move the robot joints, Ctrl + P to save an episode, and Esc to quit.")
    
    while env.viewer.is_running() and teleop.running:
        input(">> Press Enter to start recording an episode")
        env.reset()
        recorder.start_episode()
        print("Recording episode... Press P to save")

        while env.viewer.is_running() and teleop.running:
            teleop.update_controls()
            # Record Data
            obs = env.get_observations()
            recorder.record_step(obs, env.data.ctrl.copy())
            # Step the environment
            env.step()
            env.viewer.sync()
            time.sleep(env.model.opt.timestep)
            if teleop.save_requested:
                teleop.save_requested = False
                break
        recorder.save_episode()


    recorder.save_meta()
    teleop.stop()
    env.close_viewer()
    
    
if __name__ == "__main__":
    main()