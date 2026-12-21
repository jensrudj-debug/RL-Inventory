"""Retail inventory environment for reinforcement learning.

One episode = one store-and-product pair over HORIZON days.
A new random store is drawn at the start of every episode, so a single
shared policy learns to handle many different stores.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

HORIZON = 180          # days per episode
SEASON_LEN = 60        # days in one (compressed) seasonal cycle
HISTORY = 28           # days of sales history used for averages
N_REGIONS = 3
REF = 40.0             # reference demand used to scale features

# Actions (20 in total)
#   0        order nothing
#   1 - 8    order from the main supplier: 0.5, 1.0 ... 4.0 days of average demand
#   9 - 16   order the same amounts from the backup supplier (faster, costs more)
#   17 - 19  ask a nearby store to transfer 0.5, 1.0 or 1.5 days of demand
N_ACTIONS = 20
N_OBS = 26


def make_store(rng):
    """Randomly generate one store-and-product profile."""
    cost = rng.uniform(2, 10)
    lowinc = bool(rng.random() < 0.3)            # store in a lower-income area
    small = bool(rng.random() < 0.3)             # main supplier is a small supplier
    return {
        "base": rng.uniform(8, 40) * (0.85 if lowinc else 1.0),  # average units sold per day
        "noise": 0.45 if lowinc else 0.30,       # lower-income stores: noisier sales
        "amp": rng.uniform(0.1, 0.5),            # seasonal swing
        "phase": rng.uniform(0, SEASON_LEN),     # when the season peaks
        "region": int(rng.integers(0, N_REGIONS)),
        "lead": int(rng.integers(1, 5)),         # main supplier lead time (days)
        "reliab": rng.uniform(0.65, 0.85) if small else rng.uniform(0.8, 1.0),
        "small_sup": small,
        "lowinc": lowinc,
        "blead": int(rng.integers(1, 3)),        # backup supplier lead time (days)
        "cost": cost,
        "price": cost * rng.uniform(1.3, 2.0),
        "hold": 0.05 * cost,                     # holding cost per unit per day
        "spoil": rng.uniform(0.0, 0.08),         # share of stock that spoils per day
        "cap_days": rng.uniform(3, 8),           # shelf capacity in days of demand
    }


class RetailInventoryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, store=None, fairness_weight=0.0, min_small_share=0.0,
                 shift_day=None, shift_factor=1.4, target_fill=0.95, seed=None):
        super().__init__()
        self.fixed_store = store
        self.fairness_weight = fairness_weight    # penalty for low service level
        self.min_small_share = min_small_share    # guardrail: minimum order share for small suppliers
        self.shift_day = shift_day
        self.shift_factor = shift_factor
        self.target_fill = target_fill
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(-10, 10, shape=(N_OBS,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    # ---------- demand ----------
    def _mean_demand(self, t):
        s = self.s
        season = 1 + s["amp"] * np.sin(2 * np.pi * (t + s["phase"]) / SEASON_LEN)
        weekday = 1 + 0.25 * (1 if (t % 7) in (5, 6) else 0)
        promo = 1.5 if self.promo[t] else 1.0
        shift = self.shift_factor if (self.shift_day is not None and t >= self.shift_day) else 1.0
        return s["base"] * season * weekday * promo * shift

    def _draw_demand(self, t):
        sd = self.s["noise"]
        return int(self._rng.poisson(self._mean_demand(t) * self._rng.lognormal(-sd * sd / 2, sd)))

    # ---------- sales history ----------
    def recent_sales(self, n=HISTORY):
        """Sales over the last n days (28 by default). Days with a stockout hide real
        demand, so on those days we assume demand was at least the average of the
        non-stockout days."""
        s = np.array(self.sales[-n:], dtype=float)
        f = np.array(self.stockout[-n:], dtype=bool)
        if f.any() and (~f).any():
            s = np.where(f, np.maximum(s, s[~f].mean()), s)
        return s

    # ---------- state ----------
    def _obs(self):
        s, t = self.s, self.t
        recent = self.recent_sales()
        avg7, avg28 = recent[-7:].mean(), recent.mean()
        sd28 = recent.std()
        pipeline = sum(self.arrivals.values())
        phase = 2 * np.pi * (t + s["phase"]) / SEASON_LEN
        dow = 2 * np.pi * (t % 7) / 7
        region = np.zeros(N_REGIONS)
        region[s["region"]] = 1
        return np.array([
            self.on_hand / REF,                       # inventory
            pipeline / REF,                           # units on order
            self.on_hand / (avg28 + 1) / 5,           # days of cover
            avg7 / REF, avg28 / REF,                  # sales level
            (avg7 - avg28) / (avg28 + 1),             # sales trend
            self.fc_err / (avg28 + 1),                # forecast error
            sd28 / (avg28 + 1),                       # demand variability
            np.sin(phase), np.cos(phase),             # seasonality
            np.sin(dow), np.cos(dow),                 # day of week
            float(self.promo[t]),                     # promotion / event flag
            s["lead"] / 5, s["reliab"],               # main supplier
            s["blead"] / 5,                           # backup supplier lead time
            s["cost"] / 10, (s["price"] - s["cost"]) / s["price"],  # product
            s["cap_days"] / 8,                        # shelf capacity
            *region,                                  # region
            self.nb_cover / 5,                        # network: stock in nearby stores
            self.dc_cover / 10,                       # network: stock at the distribution centre
            float(np.mean(self.stockout[-HISTORY:])), # share of recent days with a stockout
            (HORIZON - t) / HORIZON,                  # time left
        ], dtype=np.float32)

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        r = self._rng
        self.s = self.fixed_store or make_store(r)
        self.t = 0
        self.promo = r.random(HORIZON + 1) < 0.05
        self.sales = [max(0, int(r.poisson(self.s["base"]))) for _ in range(HISTORY)]
        self.stockout = [False] * HISTORY
        self.on_hand = int(self.s["base"] * 3)
        self.arrivals = {}
        self.fc_err = 0.0
        self.nb_cover = r.uniform(1, 4)           # days of cover at nearby stores
        self.dc_cover = r.uniform(3, 10)          # days of cover at the distribution centre
        self.units_main = self.units_backup = self.units_transfer = 0
        self.tot = dict(cost=0.0, demand=0, sold=0, stock_sum=0.0, spoiled=0.0, stockout_days=0)
        self.recent_d, self.recent_s = [], []
        return self._obs(), {}

    def decode_action(self, a):
        """Turn an action number into (kind, units)."""
        avg28 = max(1.0, float(self.recent_sales().mean()))
        a = int(a)
        if a == 0:
            return "none", 0
        if a <= 8:
            return "main", int(round(a * 0.5 * avg28))
        if a <= 16:
            return "backup", int(round((a - 8) * 0.5 * avg28))
        return "transfer", int(round((a - 16) * 0.5 * avg28))

    def step(self, action):
        s, t, r = self.s, self.t, self._rng
        kind, qty = self.decode_action(action)
        # guardrail: keep a minimum share of orders with a small main supplier
        if kind == "backup" and s["small_sup"] and self.min_small_share > 0:
            total = self.units_main + self.units_backup
            if total > 0 and self.units_main / total < self.min_small_share:
                kind = "main"
        # limits: shelf capacity, budget, minimum order size
        pipeline = sum(self.arrivals.values())
        cap = int(s["cap_days"] * s["base"])
        qty = max(0, min(qty, cap - self.on_hand - pipeline, int(6 * s["base"])))
        moq = max(2, int(round(0.4 * s["base"])))
        if kind in ("main", "backup") and qty > 0:
            qty = min(max(qty, moq), max(0, cap - self.on_hand - pipeline))
            if qty < moq:
                qty = 0                                  # cannot meet the minimum order size
        order_cost = 0.0
        if kind == "transfer":
            qty = min(qty, int(0.3 * self.nb_cover * s["base"]))
            if qty > 0:
                self.arrivals[t + 1] = self.arrivals.get(t + 1, 0) + qty
                self.nb_cover = max(0.3, self.nb_cover - qty / s["base"])
                order_cost += 0.1 * s["cost"] * qty              # transport cost
                self.units_transfer += qty
        elif kind == "main" and qty > 0:
            ok = s["reliab"] * (0.85 if self.dc_cover < 2 else 1.0)
            delay = 0 if r.random() < ok else int(r.integers(2, 4))
            day = t + s["lead"] + delay
            self.arrivals[day] = self.arrivals.get(day, 0) + qty
            order_cost += 5.0
            self.units_main += qty
        elif kind == "backup" and qty > 0:
            delay = 0 if r.random() < 0.97 else int(r.integers(2, 4))
            day = t + s["blead"] + delay
            self.arrivals[day] = self.arrivals.get(day, 0) + qty
            order_cost += 5.0 + 0.15 * s["cost"] * qty           # fixed cost + 15% price premium
            self.units_backup += qty
        # demand and sales
        demand = self._draw_demand(t)
        sold = min(self.on_hand, demand)
        unmet = demand - sold
        self.on_hand -= sold
        # spoilage
        spoiled = self.on_hand * s["spoil"]
        self.on_hand = int(round(self.on_hand - spoiled))
        # costs: holding, lost sales, ordering, waste, markdown of excess stock
        hold = s["hold"] * self.on_hand
        short = ((s["price"] - s["cost"]) + 0.25 * s["price"]) * unmet
        waste = s["cost"] * spoiled
        markdown = 0.1 * s["cost"] * max(0, self.on_hand - 5 * s["base"])
        cost = hold + short + order_cost + waste + markdown
        # service-level floor penalty (fairness term), based on the last 7 days
        self.recent_d.append(demand)
        self.recent_s.append(sold)
        fill7 = sum(self.recent_s[-7:]) / max(1, sum(self.recent_d[-7:]))
        fair_pen = self.fairness_weight * max(0.0, self.target_fill - fill7) * s["base"] * s["cost"]
        reward = -(cost + fair_pen) / (s["base"] * s["cost"])
        # bookkeeping (we only observe sales, not true demand)
        self.fc_err = sold - float(self.recent_sales().mean())
        self.sales.append(sold)
        self.stockout.append(unmet > 0)
        tt = self.tot
        tt["cost"] += cost
        tt["demand"] += demand
        tt["sold"] += sold
        tt["stock_sum"] += self.on_hand
        tt["spoiled"] += spoiled
        tt["stockout_days"] += int(unmet > 0)
        # network update
        self.nb_cover = float(np.clip(self.nb_cover + r.normal(0.05, 0.3), 0.3, 5))
        self.dc_cover = float(np.clip(self.dc_cover + r.normal(0, 0.5), 0.5, 12))
        self.t += 1
        self.on_hand += self.arrivals.pop(self.t, 0)
        done = self.t >= HORIZON
        info = {}
        if done:
            main_total = self.units_main + self.units_backup
            info = {
                "cost_per_day": tt["cost"] / HORIZON,
                "fill_rate": tt["sold"] / max(1, tt["demand"]),
                "stockout_rate": tt["stockout_days"] / HORIZON,
                "turnover": tt["sold"] / max(1.0, tt["stock_sum"] / HORIZON),
                "waste_units": tt["spoiled"],
                "base_demand": s["base"],
                "small_sup": s["small_sup"],
                "lowinc": s["lowinc"],
                "main_share": self.units_main / main_total if main_total > 0 else 1.0,
                "backup_units": self.units_backup,
                "transfer_units": self.units_transfer,
            }
        return self._obs(), float(reward), done, False, info
