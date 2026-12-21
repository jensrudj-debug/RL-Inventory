import argparse, os
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor
from inventory_env import RetailInventoryEnv

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", type=str, default="ppo")
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--total_timesteps", type=int, default=300000)
    p.add_argument("--fairness_weight", type=float, default=0.0)
    args = p.parse_args()

    env = Monitor(RetailInventoryEnv(seed=1, fairness_weight=args.fairness_weight))
    if args.algo == "ppo":
        model = PPO("MlpPolicy", env, learning_rate=args.learning_rate, gamma=args.gamma,
                    n_steps=2048, batch_size=256, ent_coef=0.01, seed=0, verbose=1)
    else:
        model = DQN("MlpPolicy", env, learning_rate=args.learning_rate, gamma=args.gamma,
                    exploration_initial_eps=1.0, exploration_final_eps=0.05,
                    exploration_fraction=0.3, buffer_size=100000, learning_starts=2000,
                    train_freq=4, target_update_interval=1000, seed=0, verbose=1)
    model.learn(total_timesteps=args.total_timesteps)

    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    os.makedirs(model_dir, exist_ok=True)
    model.save(os.path.join(model_dir, f"{args.algo}_inventory"))
    print("Saved model to", model_dir)
