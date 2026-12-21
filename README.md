# Reinforcement learning for retail inventory management

A multi-store retail chain loses money in two ways: stockouts (lost sales and unhappy customers) and overstock
(holding cost, spoilage and markdowns). Demand changes with the season, promotions and the store, and suppliers
are not always on time. This project uses reinforcement learning (RL) to decide how much to order for each store
and product, and compares the learned policies with simple rule-based ordering. It is built in Python with
Stable-Baselines3 and run on Amazon SageMaker.

## What was built

### 1. A simulated store environment (`inventory_env.py`)
The agent learns by practicing in a simulator written with the Gymnasium interface. Each episode is 180 days for a
randomly generated store, so a single shared policy learns to handle many different stores.

- **State (26 numbers):** on-hand inventory, units on order, days of cover, recent sales and trend (corrected for
  sales hidden by stockouts), forecast error, demand variability, season and day of week, promotion flag, main
  supplier lead time and reliability, backup supplier lead time, product cost and margin, shelf capacity, region,
  stock at nearby stores and at the distribution centre, and the share of recent stockout days.
- **Actions (20 choices):** order nothing; order 0.5 to 4 days of demand from the main supplier; order the same
  amounts from a faster, pricier backup supplier; or request a transfer from a nearby store. Every order respects
  minimum order size, shelf capacity and budget.
- **Reward:** minus the daily cost (holding + lost sales + ordering + waste + markdown), scaled by store size so
  large and small stores count equally. An optional fairness term penalizes stores whose recent fill rate falls
  below 95%.
- **Randomized conditions:** each store gets its own demand level, season, supplier reliability, lead times, costs,
  spoilage and shelf size. About 30% of stores are simulated as lower-income (lower, noisier sales) and about 30%
  have a small, less reliable main supplier. The agent is never told these labels. They exist only to audit
  fairness.
- **Synthetic data:** the simulator uses made-up data designed to mimic sales history.

### 2. Data audit and cleaning
A demonstration on a deliberately messy sales table finds and repairs duplicates, missing days and values,
impossible values and spikes, flags repaired days as low confidence, and estimates demand on stockout days. The
environment applies the same stockout correction to its sales history.

### 3. Algorithms and training
- **PPO (primary) and DQN (comparison)**, both trained on the same simulator with the same seed and number of steps.
- **Hyperparameters:** learning rate, discount factor, training steps, and exploration settings for DQN.
- **Validation reward:** learning is tracked on 10 fixed stores, because the training reward is noisy (every
  episode is a different store).
- **SageMaker:** PPO also runs as a SageMaker training job (`rl_code/train.py`), with reward monitored in
  CloudWatch, and the resulting model is deployed to an inference endpoint (`rl_inference/inference.py`).

### 4. Evaluation
- **Baselines:** a reorder-point rule and a forecast-plus-safety-stock rule.
- **Held-out test:** 30 stores the agents never trained on.
- **Metrics:** cumulative reward, cost per day, fill rate, stockout rate, inventory turnover and waste.
- **Charts:** reward over time, training reward, and a comparison bar chart.
- **Strengths and weaknesses** analysis, and a PPO versus DQN decision rule.

### 5. Ethics, fairness and transparency
- **Bias check:** service levels compared by store size and by neighborhood type (lower-income and other areas).
- **Small suppliers:** the share of orders going to small suppliers is audited, with a minimum-share guardrail
  that can be switched on.
- **Fairness penalty:** an optional reward term that pushes the agent to keep service up in every store.
- **Transparency:** a decision log records the state, action and a plain-language reason for each order, so a human
  buyer can review and override decisions.

### 6. Improvements
- Learning-rate experiments and a fairness-penalty experiment, combined into a final tuned PPO model.

### 7. Adaptation to change
- Seasonality is part of the state.
- A demand-shift test (demand jumps 40% on day 90) compares policies, and the model can be updated with fresh data.
- A drift alarm compares recent sales with the same days one season earlier.
- A fallback to the baseline rule where data is thin, and an optional safety-stock floor.

### 8. Other business contexts and scaling
Written discussion of adapting the same approach to three other contexts: dynamic pricing, managing many product
categories, and food or perishables. It also covers how SageMaker helps with more data and larger training jobs, and a
timing test of training time.

## Files

| File | What it is |
| --- | --- |
| `inventory_rl.ipynb` | Notebook with all code, outputs and notes |
| `inventory_env.py` | The environment: states, actions and rewards |
| `rl_code/train.py` | Script that runs as the SageMaker training job |
| `rl_inference/inference.py` | Script the endpoint uses |
| `ppo_inventory.zip`, `dqn_inventory.zip`, `ppo_final.zip` | Trained models |
| `results_table.csv`, `decision_log.csv` | Evaluation results and the decision log |
| `reward_over_time.png`, `training_reward.png`, `comparison_bars.png` | Charts |
| `screenshots/` | CloudWatch logs, training job and endpoint |

## How to run

1. Create a SageMaker notebook instance and open JupyterLab.
2. Upload `inventory_env.py` and the notebook, then run the notebook from top to bottom.
3. When finished, delete any SageMaker endpoint and stop the notebook instance to avoid charges.

## Limitations

The simulator uses synthetic data and is simplified. Each model was trained in a single run, so results depend on the
random seed. The drift alarm is crude. Nothing here has been tested on real sales data or in a live store.
