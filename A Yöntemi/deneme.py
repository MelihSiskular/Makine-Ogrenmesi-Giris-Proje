import gymnasium as gym, highway_env
env = gym.make("parking-v0", render_mode = "rgb_array")
obs, info = env.reset(seed = 0)
print(env.action_space)
print(env.unwrapped.config)
v = env.unwrapped.vehicle
print(v. position, v.heading, v.speed, v.goal.position, v.goal.heading)