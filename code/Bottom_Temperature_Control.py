import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

print("="*78)
print("STAGE 1: Training the open-loop plant surrogate")
print("="*78)

file_path = 'Data.xlsx'
xls = pd.ExcelFile(file_path)

input_keywords = ['Feed Valve', 'Top Product Valve', 'Bottom Product Valve',
                   'Feed Temp', 'Q Con', 'Q Reb', 'Reflux Rate']
output_keywords = ['Top Temp', 'Bottom Temp', 'BZ Cons', 'Top Press']

def find_columns(df, keywords):
    found = []
    for col in df.columns:
        col_lower = col.lower()
        for kw in keywords:
            if kw.lower() in col_lower:
                found.append(col)
                break
    return found

all_data, common_input_cols = [], None
for sheet in xls.sheet_names:
    df = pd.read_excel(file_path, sheet_name=sheet, header=1).dropna(axis=1, how='all')
    df.columns = [str(c).strip() for c in df.columns]
    ic = find_columns(df, input_keywords)
    oc = find_columns(df, output_keywords)
    if common_input_cols is None:
        common_input_cols = sorted(set(ic))
        common_output_cols = sorted(set(oc))
    all_data.append(np.hstack([df[common_input_cols].values, df[common_output_cols].values]))

raw_data = np.vstack(all_data)
scaler = StandardScaler()
scaled_data = scaler.fit_transform(raw_data)
NUM_INPUTS = len(common_input_cols)
NUM_OUTPUTS = len(common_output_cols)
L = 5  # lag length

print("Inputs: ", common_input_cols)
print("Outputs:", common_output_cols)

qcon_idx = next(i for i, c in enumerate(common_input_cols) if 'q con' in c.lower())
qreb_idx = next(i for i, c in enumerate(common_input_cols) if 'q reb' in c.lower())
top_temp_idx = next(i for i, c in enumerate(common_output_cols) if 'top temp' in c.lower())
bot_temp_idx = next(i for i, c in enumerate(common_output_cols) if 'bottom temp' in c.lower())
print(f"Manipulated variables: Q Con (idx {qcon_idx}), Q Reb (idx {qreb_idx})")
print(f"Controlled variable:   Bottom Temp (idx {bot_temp_idx})")

def prep_lagged(L, scaled_data):
    X, y = [], []
    for i in range(L, len(scaled_data)):
        X.append(scaled_data[i-L:i, :NUM_INPUTS].flatten())
        y.append(scaled_data[i, NUM_INPUTS:NUM_INPUTS+NUM_OUTPUTS])
    return np.array(X), np.array(y)

X, y = prep_lagged(L, scaled_data)
Xt = torch.tensor(X, dtype=torch.float32)
yt = torch.tensor(y, dtype=torch.float32)

class PlantSurrogate(nn.Module):
    def __init__(self, i, h, o):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.ReLU(),
                                  nn.Linear(h, h), nn.ReLU(),
                                  nn.Linear(h, o))
    def forward(self, x):
        return self.net(x)

top_col, bot_col = y[:, top_temp_idx], y[:, bot_temp_idx]
extreme = (top_col > np.percentile(top_col, 92)) | (top_col < np.percentile(top_col, 8)) | \
          (bot_col > np.percentile(bot_col, 92)) | (bot_col < np.percentile(bot_col, 8))
weights_t = torch.tensor(1.0 + 8.0*extreme, dtype=torch.float32).unsqueeze(1)

torch.manual_seed(42)
plant = PlantSurrogate(NUM_INPUTS*L, 64, NUM_OUTPUTS)
opt = torch.optim.Adam(plant.parameters(), lr=1e-3)
for epoch in range(1, 801):
    opt.zero_grad()
    pred = plant(Xt)
    loss = (((pred-yt)**2).mean(dim=1, keepdim=True) * weights_t).mean()
    loss.backward()
    opt.step()
    if epoch % 200 == 0:
        print(f"  epoch {epoch}: weighted loss = {loss.item():.5f}")

plant.eval()
for p in plant.parameters():
    p.requires_grad_(False)

torch.save(plant.state_dict(), 'plant_surrogate.pt')
print("Open-loop plant model trained and frozen -> plant_surrogate.pt\n")


print("="*78)
print("STAGE 2: Defining the BOTTOM‑ONLY ANN-PI controller and simulator")
print("="*78)

top_mean, top_scale = float(scaler.mean_[NUM_INPUTS+top_temp_idx]), float(scaler.scale_[NUM_INPUTS+top_temp_idx])
bot_mean, bot_scale = float(scaler.mean_[NUM_INPUTS+bot_temp_idx]), float(scaler.scale_[NUM_INPUTS+bot_temp_idx])
qcon_mean, qcon_scale = float(scaler.mean_[qcon_idx]), float(scaler.scale_[qcon_idx])
qreb_mean, qreb_scale = float(scaler.mean_[qreb_idx]), float(scaler.scale_[qreb_idx])

QCON_REAL, QREB_REAL = raw_data[:, qcon_idx], raw_data[:, qreb_idx]
QCON_MIN, QCON_MAX = float(np.percentile(QCON_REAL, 2)), float(np.percentile(QCON_REAL, 98))
QREB_MIN, QREB_MAX = float(np.percentile(QREB_REAL, 2)), float(np.percentile(QREB_REAL, 98))
MV_CENTER = torch.tensor([(QCON_MIN+QCON_MAX)/2, (QREB_MIN+QREB_MAX)/2], dtype=torch.float32)
MV_HALFRANGE = torch.tensor([(QCON_MAX-QCON_MIN)/2, (QREB_MAX-QREB_MIN)/2], dtype=torch.float32)
RATE_LIMIT_FRAC = 0.05
MV_SLEW_LIMIT = torch.tensor([RATE_LIMIT_FRAC*(QCON_MAX-QCON_MIN),
                               RATE_LIMIT_FRAC*(QREB_MAX-QREB_MIN)], dtype=torch.float32)

BOT_REAL = raw_data[:, NUM_INPUTS+bot_temp_idx]

# Bottom setpoint range: 15th–85th percentile (as in the first code, which worked well)
SP_BOT_RANGE = (float(np.percentile(BOT_REAL, 15)), float(np.percentile(BOT_REAL, 85)))
print(f"Setpoint training range -- Bottom Temp: {SP_BOT_RANGE}")

FIXED_INPUT_MASK = torch.ones(NUM_INPUTS, dtype=torch.bool)
FIXED_INPUT_MASK[qcon_idx] = False
FIXED_INPUT_MASK[qreb_idx] = False


class ANNPIController(nn.Module):
    """Bottom‑only controller.
       Input: [sp_bot, pv_bot, e_bot, ie_bot, prev_action_qcon, prev_action_qreb] → 6 neurons.
       Output: bounded 2D action (Qcon, Qreb)."""
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden//2), nn.ReLU(),
            nn.Linear(hidden//2, 2), nn.Tanh()
        )
    def forward(self, x):
        return self.net(x)


def run_episode(controller, sp_bot, init_row_scaled_full, n_steps,
                lambda_integral, lambda_rate, lambda_u, integral_clip=8.0):
    """Closed‑loop simulation for bottom temperature only."""
    init_inputs = torch.tensor(init_row_scaled_full[:NUM_INPUTS], dtype=torch.float32)
    lag_buffer = init_inputs.unsqueeze(0).repeat(L, 1)
    fixed_inputs = init_inputs.clone()

    pv_bot = torch.tensor(init_row_scaled_full[NUM_INPUTS+bot_temp_idx]*bot_scale+bot_mean,
                          dtype=torch.float32)

    prev_action_real = torch.stack([
        fixed_inputs[qcon_idx]*qcon_scale + qcon_mean,
        fixed_inputs[qreb_idx]*qreb_scale + qreb_mean
    ])

    ie_bot = torch.tensor(0.0)
    prev_raw_action = torch.zeros(2)
    rate_pen = torch.tensor(0.0)
    effort_pen = torch.tensor(0.0)

    losses = []
    pv_bot_hist = []
    action_hist = []

    for step in range(n_steps):
        e_bot = (sp_bot - pv_bot) / bot_scale
        ie_bot = torch.clamp(ie_bot + e_bot, -integral_clip, integral_clip)

        # Controller input: only bottom‑relevant + previous actions
        ctrl_in = torch.stack([
            torch.tensor((sp_bot - bot_mean)/bot_scale, dtype=torch.float32),
            (pv_bot - bot_mean)/bot_scale,
            e_bot,
            ie_bot / integral_clip,
            prev_raw_action[0],
            prev_raw_action[1]
        ]).unsqueeze(0)

        raw_action = controller(ctrl_in)[0]
        target_action = MV_CENTER + raw_action * MV_HALFRANGE
        delta = target_action - prev_action_real
        delta_clipped = torch.clamp(delta, -MV_SLEW_LIMIT, MV_SLEW_LIMIT)
        action = prev_action_real + delta_clipped

        new_row = torch.where(FIXED_INPUT_MASK, fixed_inputs, torch.zeros(NUM_INPUTS)).clone()
        new_row[qcon_idx] = (action[0] - qcon_mean) / qcon_scale
        new_row[qreb_idx] = (action[1] - qreb_mean) / qreb_scale

        lag_buffer = torch.cat([lag_buffer[1:], new_row.unsqueeze(0)], dim=0)
        y_pred_scaled = plant(lag_buffer.flatten().unsqueeze(0))[0]

        pv_bot = y_pred_scaled[bot_temp_idx] * bot_scale + bot_mean

        e_bot_new = (sp_bot - pv_bot) / bot_scale
        losses.append(e_bot_new**2)

        if step > 0:
            rate_pen = rate_pen + torch.sum((raw_action - prev_raw_action)**2)
        effort_pen = effort_pen + torch.sum(raw_action**2)

        pv_bot_hist.append(pv_bot.item())
        action_hist.append(action.detach().numpy().copy())

        prev_raw_action = raw_action
        prev_action_real = action

    tracking_loss = torch.stack(losses).mean()
    integral_penalty = ie_bot**2
    rate_loss = rate_pen / max(1, n_steps-1)
    effort_loss = effort_pen / n_steps
    total_loss = (tracking_loss +
                  lambda_integral * integral_penalty +
                  lambda_rate * rate_loss +
                  lambda_u * effort_loss)
    return total_loss, np.array(pv_bot_hist), np.array(action_hist)


def sample_init_row(rng):
    idx = rng.integers(L, len(scaled_data))
    return scaled_data[idx].copy()


def train_controller(hidden, lr, lambda_integral, lambda_rate, lambda_u,
                     n_epochs, n_steps_per_episode, seed=0, verbose=False):
    torch.manual_seed(seed)
    controller = ANNPIController(hidden=hidden)
    optimizer = torch.optim.Adam(controller.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    loss_history = []
    for epoch in range(1, n_epochs+1):
        sp_bot = float(rng.uniform(*SP_BOT_RANGE))
        init_row = sample_init_row(rng)
        optimizer.zero_grad()
        loss, _, _ = run_episode(controller, sp_bot, init_row, n_steps_per_episode,
                                 lambda_integral, lambda_rate, lambda_u)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(controller.parameters(), 1.0)
        optimizer.step()
        loss_history.append(loss.item())
        if verbose and epoch % max(1, n_epochs//10) == 0:
            print(f"    epoch {epoch:4d}/{n_epochs}  SP_bot={sp_bot:5.1f}  loss={loss.item():.5f}")
    return controller, loss_history

print("Bottom‑only controller architecture and simulator ready.\n")


print("="*78)
print("STAGE 3: COA searching controller hyperparameters (bottom‑only)")
print("="*78)

class CuckooOptimizationAlgorithm:
    def __init__(self, cost_func, n_var, var_min, var_max,
                 n_pop_init=6, n_max=8, egg_min=2, egg_max=3,
                 alpha=1.0, p_kill=0.10, max_iter=4, seed=None):
        self.cost_func = cost_func
        self.n_var = n_var
        self.var_min = np.asarray(var_min, dtype=float)
        self.var_max = np.asarray(var_max, dtype=float)
        self.n_pop_init, self.n_max = n_pop_init, n_max
        self.egg_min, self.egg_max = egg_min, egg_max
        self.alpha, self.p_kill, self.max_iter = alpha, p_kill, max_iter
        self.rng = np.random.default_rng(seed)
        self.history = []

    def _profit(self, h):
        return -np.apply_along_axis(self.cost_func, 1, h)

    def _clip(self, h):
        return np.clip(h, self.var_min, self.var_max)

    def optimize(self, verbose=False):
        self.habitats = self.rng.uniform(self.var_min, self.var_max,
                                         size=(self.n_pop_init, self.n_var))
        self.profits = self._profit(self.habitats)
        idx = np.argmax(self.profits)
        self.best_profit, self.best_habitat = self.profits[idx], self.habitats[idx].copy()
        self.history.append(-self.best_profit)
        for it in range(1, self.max_iter+1):
            n = self.habitats.shape[0]
            num_eggs = self.rng.integers(self.egg_min, self.egg_max+1, size=n)
            var_range = self.var_max - self.var_min
            elr = self.alpha * (num_eggs / num_eggs.sum())[:, None] * var_range[None, :]
            eggs = []
            for i, ne in enumerate(num_eggs):
                if ne == 0:
                    continue
                off = self.rng.uniform(-elr[i], elr[i], size=(ne, self.n_var))
                eggs.append(self._clip(self.habitats[i] + off))
            eggs = np.vstack(eggs) if eggs else np.empty((0, self.n_var))
            egg_profits = self._profit(eggs) if eggs.shape[0] else np.empty((0,))
            if eggs.shape[0]:
                n_survive = max(0, int(np.ceil(eggs.shape[0] * (1 - self.p_kill))))
                order = np.argsort(egg_profits)[::-1][:n_survive]
                eggs, egg_profits = eggs[order], egg_profits[order]
            merged_h = np.vstack([self.habitats, eggs]) if eggs.shape[0] else self.habitats
            merged_p = np.concatenate([self.profits, egg_profits]) if egg_profits.shape[0] else self.profits
            if merged_h.shape[0] > self.n_max:
                order = np.argsort(merged_p)[::-1][:self.n_max]
                merged_h, merged_p = merged_h[order], merged_p[order]
            self.habitats, self.profits = merged_h, merged_p
            best = self.habitats[np.argmax(self.profits)].copy()
            order = np.argsort(self.profits)
            for i in order[:len(order)//2]:
                lam = self.rng.uniform(0, 1)
                self.habitats[i] = self._clip(self.habitats[i] + lam * (best - self.habitats[i]))
            self.profits = self._profit(self.habitats)
            idx = np.argmax(self.profits)
            if self.profits[idx] > self.best_profit:
                self.best_profit, self.best_habitat = self.profits[idx], self.habitats[idx].copy()
            self.history.append(-self.best_profit)
            if verbose:
                print(f"  [COA] iter {it}/{self.max_iter}: best proxy loss = {-self.best_profit:.5f}")
        return self.best_habitat, -self.best_profit, self.history

coa_var_min = [24, -4.0, 0.0, 0.0, 0.0]
coa_var_max = [96, -2.5, 0.20, 0.20, 0.01]

def decode(vec):
    hidden = int(np.clip(round(vec[0]), 24, 96))
    lr = 10.0 ** vec[1]
    return hidden, lr, vec[2], vec[3], vec[4]

PROXY_EPOCHS, PROXY_STEPS = 20, 15

def coa_cost_func(vec):
    hidden, lr, lam_i, lam_r, lam_u = decode(vec)
    _, hist = train_controller(hidden=hidden, lr=lr,
                               lambda_integral=lam_i, lambda_rate=lam_r, lambda_u=lam_u,
                               n_epochs=PROXY_EPOCHS, n_steps_per_episode=PROXY_STEPS, seed=7)
    return float(np.mean(hist[-6:]))

t0 = time.time()
coa = CuckooOptimizationAlgorithm(coa_cost_func, n_var=5,
                                  var_min=coa_var_min, var_max=coa_var_max,
                                  n_pop_init=6, n_max=8, egg_min=2, egg_max=3,
                                  max_iter=4, seed=42)
best_vec, best_cost, coa_history = coa.optimize(verbose=True)
hidden_best, lr_best, lam_i_best, lam_r_best, lam_u_best = decode(best_vec)
print(f"COA search took {time.time()-t0:.1f}s")
print(f"Best hyperparameters: hidden={hidden_best}, lr={lr_best:.5f}, "
      f"lambda_integral={lam_i_best:.4f}, lambda_rate={lam_r_best:.4f}, lambda_u={lam_u_best:.5f}")
print(f"Best proxy loss: {best_cost:.5f}\n")

print("="*78)
print("STAGE 4: Full controller training (bottom‑only) with COA-chosen hyperparameters")
print("="*78)

t0 = time.time()
controller, full_history = train_controller(
    hidden=hidden_best, lr=lr_best,
    lambda_integral=lam_i_best, lambda_rate=lam_r_best, lambda_u=lam_u_best,
    n_epochs=600, n_steps_per_episode=25, seed=42, verbose=True
)
print(f"Full training took {time.time()-t0:.1f}s")
print(f"Loss: {full_history[0]:.4f} -> {full_history[-1]:.4f}  (last-20 avg: {np.mean(full_history[-20:]):.4f})")

torch.save(controller.state_dict(), 'ann_pi_controller_final.pt')
print("Trained controller saved -> ann_pi_controller_final.pt\n")


print("="*78)
print("STAGE 5: Validating across FRESH random bottom‑temperature setpoints (different seed)")
print("="*78)

controller.eval()
rng = np.random.default_rng(999)

print(f"{'SP_bot':>8} {'final_bot':>10} {'err_bot':>8}")
print("-"*30)
errs_bot, results = [], []
with torch.no_grad():
    for i in range(15):
        sp_bot = float(rng.uniform(*SP_BOT_RANGE))
        init_row = sample_init_row(rng)
        _, pv_bot_hist, _ = run_episode(controller, sp_bot, init_row, n_steps=60,
                                        lambda_integral=0.0, lambda_rate=0.0, lambda_u=0.0)
        err_bot = pv_bot_hist[-1] - sp_bot
        errs_bot.append(err_bot)
        results.append((sp_bot, pv_bot_hist))
        print(f"{sp_bot:8.2f} {pv_bot_hist[-1]:10.3f} {err_bot:8.3f}")

print("-"*30)
print(f"Mean |error|: {np.mean(np.abs(errs_bot)):.3f} C")
print(f"Max  |error|: {np.max(np.abs(errs_bot)):.3f} C")

# Plot selected trajectories
fig, axes = plt.subplots(2, 3, figsize=(14, 6))
for ax, (sp, hist) in zip(axes.flat, [results[i] for i in [0, 3, 6, 8, 11, 13]]):
    ax.plot(hist, label='Bottom Temp (PV)', color='tab:orange')
    ax.axhline(sp, color='tab:orange', linestyle='--', alpha=0.6, label='SP')
    ax.set_title(f'SP_bot={sp:.1f}')
    ax.set_xlabel('Step')
    ax.grid(alpha=0.3)
    if ax == axes.flat[0]:
        ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig('bottom_only_validation.png', dpi=140)
plt.close()
print("\nValidation plot saved -> bottom_only_validation.png")
print("\nPipeline complete.")

if __name__ == "__main__":
    MY_BOT_SP = 88   # Desired Bottom Temperature (°C)

    print("\n" + "="*78)
    print(f"USER-DEFINED TEST: Bottom SP = {MY_BOT_SP}°C")
    print("="*78)

    init_idx = 100
    init_row = scaled_data[init_idx].copy()

    controller.eval()
    with torch.no_grad():
        _, pv_bot_hist, _ = run_episode(controller, MY_BOT_SP, init_row,
                                        n_steps=80,
                                        lambda_integral=0.0, lambda_rate=0.0, lambda_u=0.0)

        final_bot = pv_bot_hist[-1]
        err_bot = final_bot - MY_BOT_SP

        print(f"\nInitial Bottom Temp: {init_row[NUM_INPUTS+bot_temp_idx]*bot_scale + bot_mean:.2f}°C")
        print(f"\nFinal Bottom Temp:   {final_bot:.3f}°C  (Error: {err_bot:+.3f}°C)")

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(pv_bot_hist, label='Bottom Temp (PV)', color='tab:orange', linewidth=2)
        ax.axhline(MY_BOT_SP, color='tab:orange', linestyle='--', alpha=0.7, label='SP')
        ax.set_xlabel('Simulation Step')
        ax.set_ylabel('Temperature (°C)')
        ax.set_title(f'Bottom Temperature Response: SP={MY_BOT_SP}°C')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()