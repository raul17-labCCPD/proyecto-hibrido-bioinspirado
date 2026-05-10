import gymnasium as gym
import minigrid
import numpy as np

class RescueEnvWrapper(gym.ObservationWrapper):
    def __init__(self, env_id="MiniGrid-Empty-8x8-v0", render_mode=None):
        env = gym.make(env_id, max_episode_steps=100, render_mode=render_mode)
        super().__init__(env)
        self.observation_space = gym.spaces.Box(low=0, high=1, shape=(3,), dtype=np.float32)
        self.grid_size = env.unwrapped.width
        self.action_space = gym.spaces.Discrete(3)

    def observation(self, obs):
        pos = self.unwrapped.agent_pos
        direction = self.unwrapped.agent_dir 
        return np.array([pos[0] / self.grid_size, pos[1] / self.grid_size, direction / 3.0], dtype=np.float32)