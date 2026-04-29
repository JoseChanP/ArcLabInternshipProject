import mujoco
import mujoco.viewer
import numpy as np
from pynput import keyboard
import time

JOINT_CTRL = {
    'joint1': 0,
    'joint2': 1,
    'joint3': 2,
    'joint4': 3,
    'joint5': 4,
    'joint6': 5,
    'joint7': 6,
    'gripper_joint': 7
}

JOINT_SPEED = 1
GRIPPER_SPEED = 5000

class KeyboardTeleop:
    def __init__(self, env):
        self.env = env
        self.targets = self.env.data.ctrl.copy()
        self.pressed_keys = set()
        self.running = True
        
        self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        self.listener.start()

        self.save_requested = False
        
    def on_press(self, key):
        self.pressed_keys.add(key)
        if key == keyboard.Key.esc:
            self.running = False
        if key == keyboard.KeyCode.from_char('p'):
            self.save_requested = True
            
    def on_release(self, key):
        self.pressed_keys.discard(key)
        
    def _is_pressed(self, char):
        return keyboard.KeyCode.from_char(char) in self.pressed_keys
    
    def update_controls(self):
        ctrl_held = (keyboard.Key.ctrl_l in self.pressed_keys)
        if not ctrl_held:
            return
        dt = self.env.model.opt.timestep
        if self._is_pressed('q'):
            self.targets[JOINT_CTRL['joint1']] += JOINT_SPEED * dt
        if self._is_pressed('a'):
            self.targets[JOINT_CTRL['joint1']] -= JOINT_SPEED * dt
        if self._is_pressed('w'):
            self.targets[JOINT_CTRL['joint2']] += JOINT_SPEED * dt
        if self._is_pressed('s'):
            self.targets[JOINT_CTRL['joint2']] -= JOINT_SPEED * dt
        if self._is_pressed('e'):
            self.targets[JOINT_CTRL['joint3']] += JOINT_SPEED  * dt
        if self._is_pressed('d'):
            self.targets[JOINT_CTRL['joint3']] -= JOINT_SPEED * dt
        if self._is_pressed('r'):
            self.targets[JOINT_CTRL['joint4']] += JOINT_SPEED * dt
        if self._is_pressed('f'):
            self.targets[JOINT_CTRL['joint4']] -= JOINT_SPEED * dt
        if self._is_pressed('t'):
            self.targets[JOINT_CTRL['joint5']] += JOINT_SPEED * dt
        if self._is_pressed('g'):
            self.targets[JOINT_CTRL['joint5']] -= JOINT_SPEED * dt 
        if self._is_pressed('y'):
            self.targets[JOINT_CTRL['joint6']] += JOINT_SPEED * dt
        if self._is_pressed('h'):
            self.targets[JOINT_CTRL['joint6']] -= JOINT_SPEED * dt
        if self._is_pressed('u'):
            self.targets[JOINT_CTRL['joint7']] += JOINT_SPEED * dt
        if self._is_pressed('j'):
            self.targets[JOINT_CTRL['joint7']] -= JOINT_SPEED * dt
        if self._is_pressed('i'):
            self.targets[JOINT_CTRL['gripper_joint']] += GRIPPER_SPEED * dt
        if self._is_pressed('k'):
            self.targets[JOINT_CTRL['gripper_joint']] -= GRIPPER_SPEED * dt

        for i in range(self.env.model.nu):
            min = self.env.model.actuator_ctrlrange[i, 0]
            max = self.env.model.actuator_ctrlrange[i, 1]
            self.targets[i] = np.clip(self.targets[i], min, max)
        self.env.data.ctrl[:] = self.targets
    def stop(self):
        self.running = False
        self.listener.stop()    