import json, os
import numpy as np
from stable_baselines3 import PPO, DQN

def model_fn(model_dir):
    for name, algo in (("ppo_inventory.zip", PPO), ("dqn_inventory.zip", DQN)):
        path = os.path.join(model_dir, name)
        if os.path.exists(path):
            return algo.load(path)
    raise FileNotFoundError("No saved model found in " + model_dir)

def input_fn(request_body, content_type="application/json"):
    return np.array(json.loads(request_body)["state"], dtype=np.float32)

def predict_fn(state, model):
    action, _ = model.predict(state, deterministic=True)
    return int(action)

def output_fn(prediction, accept="application/json"):
    return json.dumps({"action": prediction}), "application/json"
