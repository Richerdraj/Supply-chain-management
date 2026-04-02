# ===================== IMPORTS =====================
import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO


# ===================== LOAD DATA =====================
df = pd.read_csv(
    "C:\\Users\\richerd\\Downloads\\archive\\DataCoSupplyChainDataset.csv",
    encoding="latin1"
)

df = df[
    [
        "Order Item Quantity",
        "Sales",
        "Order Item Product Price",
        "Order Item Discount",
        "Days for shipping (real)",
        "Days for shipment (scheduled)",
        "Order Profit Per Order"
    ]
].dropna()

df["lead_time_diff"] = (
    df["Days for shipping (real)"]
    - df["Days for shipment (scheduled)"]
)


# ===================== CATBOOST: PROFIT PREDICTION =====================
X = df[
    [
        "Order Item Quantity",
        "Sales",
        "Order Item Product Price",
        "Order Item Discount",
        "lead_time_diff"
    ]
]

y = df["Order Profit Per Order"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

profit_model = CatBoostRegressor(
    iterations=400,
    depth=8,
    learning_rate=0.1,
    loss_function="RMSE",
    verbose=False
)

profit_model.fit(X_train, y_train)

y_pred = profit_model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- PROFIT PREDICTION (CatBoost) ---")
print("RMSE:", round(rmse, 2))
print("MAE :", round(mae, 2))
print("R²  :", round(r2, 3))


# ===================== RL ENVIRONMENT =====================
class ProfitOptimizationEnv(gym.Env):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.action_space = spaces.Box(low=0, high=50, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0, high=10000, shape=(5,), dtype=np.float32)
        self.inventory = 100
        self.current_step = 0
        self.max_steps = 30

    def reset(self, seed=None):
        self.inventory = 100
        self.current_step = 0
        return np.zeros(5, dtype=np.float32), {}

    def step(self, action):
        reorder = int(action[0])
        self.inventory += reorder

        sample = df.sample(1)

        features = sample[
            [
                "Order Item Quantity",
                "Sales",
                "Order Item Product Price",
                "Order Item Discount",
                "lead_time_diff"
            ]
        ]

        predicted_profit = self.model.predict(features)[0]
        demand = int(sample["Order Item Quantity"].values[0])

        sold = min(self.inventory, demand)
        realized_profit = sold * predicted_profit

        self.inventory -= sold
        stockout = max(0, demand - sold)

        holding_cost = self.inventory * 0.5
        stockout_cost = stockout * 2

        reward = realized_profit - holding_cost - stockout_cost

        self.current_step += 1
        done = self.current_step >= self.max_steps

        next_state = np.array(
            [
                predicted_profit,
                sold,
                self.inventory,
                holding_cost,
                stockout
            ],
            dtype=np.float32
        )

        return next_state, reward, done, False, {}


# ===================== TRAIN RL (PPO) =====================
env = ProfitOptimizationEnv(profit_model)

ppo_agent = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    gamma=0.99,
    n_steps=512,
    verbose=1
)

ppo_agent.learn(total_timesteps=5000)


# ===================== EVALUATE RL =====================
episode_rewards = []

for _ in range(10):
    obs, _ = env.reset()
    total_reward = 0
    done = False

    while not done:
        action, _ = ppo_agent.predict(obs)
        obs, reward, done, _, _ = env.step(action)
        total_reward += reward

    episode_rewards.append(total_reward)

print("\n--- RL PROFIT OPTIMIZATION ---")
print("Average Reward :", round(np.mean(episode_rewards), 2))
print("Reward Variance:", round(np.var(episode_rewards), 2))


# ===================== SAVE GRAPHS =====================
plt.figure()
plt.hist(y_test - y_pred, bins=30)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Profit Prediction Error Distribution")
plt.savefig("profit_prediction_error.png", dpi=300)
plt.close()

plt.figure()
plt.plot(episode_rewards, marker="o")
plt.xlabel("Episode")
plt.ylabel("Cumulative Profit (Reward)")
plt.title("RL Profit Optimization: Reward vs Episodes")
plt.savefig("profit_rl_reward_vs_episodes.png", dpi=300)
plt.close()

print("\nGraphs saved:")
print(" - profit_prediction_error.png")
print(" - profit_rl_reward_vs_episodes.png")


# ===================== FINAL SUMMARY =====================
print("\n--- FINAL SUMMARY ---")
print(f"CatBoost Profit Prediction → RMSE={rmse:.2f}, MAE={mae:.2f}, R²={r2:.3f}")
print("RL Optimization → Profit-maximizing inventory policy learned")
