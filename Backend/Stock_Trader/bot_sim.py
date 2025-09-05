import pandas as pd
import numpy as np
import random
import math

POP_SIZE = 20
TOP_K = 5
GENERATIONS = 50
MUTATION_STD = 0.1
INITIAL_CASH = 100000.0
MAX_POSITION_SIZE = 1.0
TRANSACTION_FEE = 0.0005

class TradingBot:
    def __init__(self, weight_dim=8):
        self.w = np.random.normal(0, 1, size=(3, weight_dim)) * 0.1
        self.b = np.zeros(3)
        self.fitness = None
        self.history = None

    def act(self, features):
        logits = self.w.dot(features) + self.b
        ex = np.exp(logits - np.max(logits))
        probs = ex / (ex.sum() + 1e-12)
        action = np.random.choice([0, 1, 2], p=probs)
        return int(action)

    def clone(self):
        nb = TradingBot(weight_dim=self.w.shape[1])
        nb.w = np.copy(self.w)
        nb.b = np.copy(self.b)
        return nb

    def mutate(self, std=MUTATION_STD):
        self.w += np.random.normal(0, std, size=self.w.shape)
        self.b += np.random.normal(0, std, size=self.b.shape)

class SimpleBacktest:
    def __init__(self, initial_cash=INITIAL_CASH, transact_fee=TRANSACTION_FEE):
        self.initial_cash = initial_cash
        self.fee = transact_fee

    def run_bot(self, bot, data):
        cash = self.initial_cash
        shares = 0.0
        equity_curve = []
        rows = [row for _, row in data.iterrows()]

        for idx in range(len(rows)):
            if idx < 6:
                equity_curve.append(cash)
                continue

            window = rows[idx-5:idx+1]
            closes = np.array([r['Close'] for r in window])
            opens = np.array([r['Open'] for r in window])
            volumes = np.array([r['Volume'] for r in window])

            rets = np.diff(closes) / closes[:-1]
            ret_features = np.zeros(5)
            ret_features[:len(rets)] = rets

            short_ma = closes[-3:].mean() if len(closes) >= 3 else closes.mean()
            long_ma = closes.mean()
            ma_diff = (short_ma - long_ma) / (long_ma + 1e-9)
            vol_rel = (volumes[-1] / (volumes.mean() + 1e-9)) - 1.0
            candle = (closes[-1] - opens[-1]) / (opens[-1] + 1e-9)

            features = np.concatenate([ret_features, [ma_diff, vol_rel, candle]])
            features = np.nan_to_num(features)

            action = bot.act(features)
            price = closes[-1]

            if action == 2 and cash > 0:
                budget = cash * MAX_POSITION_SIZE
                qty = budget / price
                shares += qty
                cash -= qty * price * (1 + self.fee)
            elif action == 0 and shares > 0:
                cash += shares * price * (1 - self.fee)
                shares = 0

            equity = cash + shares * price
            equity_curve.append(equity)

        final_value = cash + shares * rows[-1]['Close']
        bot.fitness = final_value
        bot.history = {"equity_curve": equity_curve, "final_value": final_value}
        return final_value

def evolve(data, pop_size=20, top_k=5, generations=50, mutation_std=0.1, callback=None):
    pop = [TradingBot() for _ in range(pop_size)]
    best_history = []
    best_bot = None
    best_value_seen = -float("inf")

    for gen in range(generations):
        fitness_list = []
        for bot in pop:
            val = SimpleBacktest().run_bot(bot, data)
            fitness_list.append(val)

        sorted_idx = np.argsort(fitness_list)[::-1]
        best_indices = sorted_idx[:top_k]

        new_pop = [pop[i].clone() for i in best_indices]
        while len(new_pop) < pop_size:
            parent = random.choice(best_indices)
            child = pop[parent].clone()
            child.mutate(mutation_std)
            new_pop.append(child)

        pop = new_pop

        best_val = fitness_list[best_indices[0]]
        best_history.append({"generation": gen + 1, "bestFitness": best_val})

        if best_val > best_value_seen:
            best_value_seen = best_val
            best_bot = pop[best_indices[0]].clone()

        if callback:
            callback(gen + 1, best_val)

    return best_bot, best_history
