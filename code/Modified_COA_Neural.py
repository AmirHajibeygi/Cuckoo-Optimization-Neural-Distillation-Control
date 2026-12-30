import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

class CuckooOptimizationAlgorithm:
    def __init__(self, cost_func, n_var, var_min, var_max,
                 n_pop_init=20, n_max=40, egg_min=5, egg_max=20,
                 alpha=1.0, p_kill=0.10, n_clusters=3,
                 lambda_range=(0.0, 1.0), omega=np.pi / 6,
                 max_iter=100, conv_ratio=0.95, conv_tol=1e-3, seed=None):
        self.cost_func = cost_func
        self.n_var = n_var
        self.var_min = np.full(n_var, var_min, dtype=float) if np.isscalar(var_min) else np.asarray(var_min, dtype=float)
        self.var_max = np.full(n_var, var_max, dtype=float) if np.isscalar(var_max) else np.asarray(var_max, dtype=float)
        self.n_pop_init = n_pop_init
        self.n_max = n_max
        self.egg_min = egg_min
        self.egg_max = egg_max
        self.alpha = alpha
        self.p_kill = p_kill
        self.n_clusters = n_clusters
        self.lambda_range = lambda_range
        self.omega = omega
        self.max_iter = max_iter
        self.conv_ratio = conv_ratio
        self.conv_tol = conv_tol
        self.rng = np.random.default_rng(seed)
        self.habitats = None
        self.profits = None
        self.best_habitat = None
        self.best_profit = -np.inf
        self.history = []
        self.current_iter = 0

    def _profit(self, habitats):
        costs = np.apply_along_axis(self.cost_func, 1, habitats)
        return -costs

    def _clip(self, habitats):
        return np.clip(habitats, self.var_min, self.var_max)

    def initialize_population(self):
        habitats = self.rng.uniform(self.var_min, self.var_max,
                                     size=(self.n_pop_init, self.n_var))
        self.habitats = habitats
        self.profits = self._profit(habitats)
        self._update_best()

    def dedicate_eggs(self):
        n = self.habitats.shape[0]
        return self.rng.integers(self.egg_min, self.egg_max + 1, size=n)

    def compute_elr(self, num_eggs):
        total_eggs = num_eggs.sum()
        var_range = self.var_max - self.var_min
        elr = self.alpha * (num_eggs / total_eggs)[:, None] * var_range[None, :]
        return elr

    def lay_eggs(self, num_eggs, elr):
        eggs = []
        for i, n_eggs in enumerate(num_eggs):
            if n_eggs == 0:
                continue
            offsets = self.rng.uniform(-elr[i], elr[i], size=(n_eggs, self.n_var))
            new_eggs = self._clip(self.habitats[i] + offsets)
            eggs.append(new_eggs)
        eggs = np.vstack(eggs) if eggs else np.empty((0, self.n_var))
        return eggs

    def kill_detected_eggs(self, eggs, egg_profits):
        n_eggs = eggs.shape[0]
        if n_eggs == 0:
            return eggs, egg_profits
        n_survive = max(0, int(np.ceil(n_eggs * (1 - self.p_kill))))
        order = np.argsort(egg_profits)[::-1]
        keep = order[:n_survive]
        return eggs[keep], egg_profits[keep]

    def hatch_and_evaluate(self, surviving_eggs, surviving_profits):
        return surviving_eggs, surviving_profits

    def limit_population(self, habitats, profits):
        if habitats.shape[0] <= self.n_max:
            return habitats, profits
        order = np.argsort(profits)[::-1]
        keep = order[:self.n_max]
        return habitats[keep], profits[keep]

    def _kmeans(self, X, k, n_iter=50):
        n = X.shape[0]
        k = max(1, min(k, n))
        idx = self.rng.choice(n, size=k, replace=False)
        centers = X[idx].copy()
        labels = np.full(n, -1, dtype=int)
        for _ in range(n_iter):
            dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                members = X[labels == c]
                if len(members) > 0:
                    centers[c] = members.mean(axis=0)
        return labels

    def cluster_and_migrate(self):
        n = self.habitats.shape[0]
        if n <= 1:
            return
        labels = self._kmeans(self.habitats, self.n_clusters)
        societies = np.unique(labels)
        mean_profits = [self.profits[labels == s].mean() for s in societies]
        best_society = societies[int(np.argmax(mean_profits))]
        best_members = np.where(labels == best_society)[0]
        goal_idx = best_members[np.argmax(self.profits[best_members])]
        goal_habitat = self.habitats[goal_idx].copy()
        migrating = np.where(labels != best_society)[0]
        new_habitats = self.habitats.copy()
        for i in migrating:
            lam = self.rng.uniform(*self.lambda_range)
            direction = goal_habitat - self.habitats[i]
            step = lam * direction
            deviation = self.rng.uniform(-self.omega, self.omega, size=self.n_var)
            new_habitats[i] = self.habitats[i] + step + deviation * np.linalg.norm(step)
        new_habitats = self._clip(new_habitats)
        self.habitats = new_habitats
        self.profits = self._profit(self.habitats)

    def _update_best(self):
        idx = np.argmax(self.profits)
        if self.profits[idx] > self.best_profit:
            self.best_profit = self.profits[idx]
            self.best_habitat = self.habitats[idx].copy()

    def _converged(self):
        var_range = self.var_max - self.var_min
        var_range = np.where(var_range == 0, 1.0, var_range)
        normalized = (self.habitats - self.best_habitat) / var_range
        dist = np.sqrt(np.mean(normalized ** 2, axis=1))
        frac_near_best = np.mean(dist < self.conv_tol)
        return frac_near_best >= self.conv_ratio

    def optimize(self, verbose=False):
        self.initialize_population()
        self.history.append(-self.best_profit)
        for it in range(1, self.max_iter + 1):
            self.current_iter = it
            num_eggs = self.dedicate_eggs()
            elr = self.compute_elr(num_eggs)
            eggs = self.lay_eggs(num_eggs, elr)
            egg_profits = self._profit(eggs) if eggs.shape[0] else np.empty((0,))
            eggs, egg_profits = self.kill_detected_eggs(eggs, egg_profits)
            new_cuckoos, new_profits = self.hatch_and_evaluate(eggs, egg_profits)
            merged_habitats = np.vstack([self.habitats, new_cuckoos]) if new_cuckoos.shape[0] else self.habitats
            merged_profits = np.concatenate([self.profits, new_profits]) if new_profits.shape[0] else self.profits
            self.habitats, self.profits = self.limit_population(merged_habitats, merged_profits)
            self.cluster_and_migrate()
            self._update_best()
            self.history.append(-self.best_profit)
            if verbose:
                print(f"Iter {it:3d}  |  best cost = {-self.best_profit:.6f}")
            if self._converged():
                if verbose:
                    print(f"Converged at iteration {it} (>={self.conv_ratio:.0%} of population within {self.conv_tol} of best habitat).")
                break
        return self.best_habitat, -self.best_profit, self.history


class ModifiedCuckooOptimizationAlgorithm(CuckooOptimizationAlgorithm):
    def __init__(self, *args, c=10, n_worst=5, egg_min_worst=5, **kwargs):
        super().__init__(*args, **kwargs)
        self.c = c
        self.n_worst = n_worst
        self.egg_min_worst = egg_min_worst
        self.e = self.var_max - self.var_min

    def dedicate_eggs(self):
        n = self.habitats.shape[0]
        num_eggs = np.empty(n, dtype=int)
        order = np.argsort(self.profits)              # worst -> best
        n_worst = min(self.n_worst, n)
        worst_idx = order[:n_worst]
        rest_idx = order[n_worst:]
        num_eggs[worst_idx] = self.egg_min_worst
        if rest_idx.size > 0:
            ranks = np.argsort(np.argsort(self.profits[rest_idx]))
            m = rest_idx.size
            scaled = ranks / (m - 1) if m > 1 else np.zeros(m)
            low, high = self.egg_min_worst + 1, self.egg_max
            num_eggs[rest_idx] = np.round(low + scaled * (high - low)).astype(int)
        return num_eggs

    def _maybe_shrink_e(self):
        t = self.max_iter / self.c
        if t <= 0:
            return
        a = np.floor(self.current_iter / t) + 1
        self.e = (self.var_max - self.var_min) / a

    def compute_elr(self, num_eggs):
        self._maybe_shrink_e()
        total_eggs = num_eggs.sum()
        elr = self.alpha * (num_eggs / total_eggs)[:, None] * self.e[None, :]
        return elr


file_path = 'Data.xlsx'
xls = pd.ExcelFile(file_path)

input_keywords = [
    'Top Product Valve', 'Bottom Product Valve', 'Feed Temp',
    'Q Con', 'Q Reb', 'Reflux Rate',
    'MEOH in Feed', 'BZ in Feed', 'H2 in Feed'
]
output_keywords = ['Top Temp', 'Bottom Temp', 'BZ Cons', 'Top Press']

def find_columns(df, keywords, exact=False):
    found = []
    for col in df.columns:
        col_lower = col.lower()
        for kw in keywords:
            kw_lower = kw.lower()
            if exact:
                if col_lower == kw_lower:
                    found.append(col)
                    break
            else:
                if kw_lower in col_lower:
                    found.append(col)
                    break
    return found
all_sheet_input_cols = []
all_sheet_output_cols = []
sheet_data = []

for sheet in xls.sheet_names:
    df = pd.read_excel(file_path, sheet_name=sheet, header=1).dropna(axis=1, how='all')
    df.columns = [str(c).strip() for c in df.columns]
    input_cols = find_columns(df, input_keywords, exact=False)
    output_cols = find_columns(df, output_keywords, exact=False)
    if len(input_cols) > 0 and len(output_cols) > 0:
        all_sheet_input_cols.append(set(input_cols))
        all_sheet_output_cols.append(set(output_cols))
        sheet_data.append((sheet, df, input_cols, output_cols))
    else:
        print(f"Warning: Sheet '{sheet}' has no valid input/output columns. Skipping.")

if not sheet_data:
    raise ValueError("No valid sheets with required columns found.")

common_input_cols = set.intersection(*all_sheet_input_cols) if all_sheet_input_cols else set()
common_output_cols = set.intersection(*all_sheet_output_cols) if all_sheet_output_cols else set()
if not common_input_cols or not common_output_cols:
    raise ValueError("No common input or output columns across sheets. Check column names.")

common_input_cols = sorted(common_input_cols)
common_output_cols = sorted(common_output_cols)

print(f"Common input columns: {common_input_cols}")
print(f"Common output columns: {common_output_cols}")

all_data = []
for sheet, df, _, _ in sheet_data:
    selected_in = df[common_input_cols].values
    selected_out = df[common_output_cols].values
    all_data.append(np.hstack([selected_in, selected_out]))

raw_data = np.vstack(all_data)
scaler = StandardScaler()
scaled_data = scaler.fit_transform(raw_data)

NUM_INPUTS = len(common_input_cols)
NUM_OUTPUTS = len(common_output_cols)
print(f"Using {NUM_INPUTS} input features and {NUM_OUTPUTS} output features.")


def weights_to_vector(model):
    return np.concatenate([p.data.view(-1).cpu().numpy() for p in model.parameters()])

def vector_to_weights(vec, model):
    idx = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(torch.tensor(vec[idx:idx + numel], dtype=torch.float32).view(p.shape))
        idx += numel

def prepare_lagged_data(L, scaled_data):
    X, y = [], []
    for i in range(L, len(scaled_data)):
        X.append(scaled_data[i - L:i, :NUM_INPUTS].flatten())
        y.append(scaled_data[i, NUM_INPUTS:NUM_INPUTS + NUM_OUTPUTS])
    X, y = np.array(X), np.array(y)
    train_size = int(len(X) * 0.8)
    return (torch.tensor(X[:train_size], dtype=torch.float32),
            torch.tensor(y[:train_size], dtype=torch.float32),
            torch.tensor(X[train_size:], dtype=torch.float32),
            torch.tensor(y[train_size:], dtype=torch.float32),
            y[train_size:])

def run_mcoa_nn(scaled_data, scaler,
                 L=5, N_h=16,
                 max_iter=300, n_pop_init=20, n_max=40,
                 egg_min=5, egg_max=20, alpha=1.0, p_kill=0.10,
                 n_clusters=3, w_bound=2.0, seed=42,
                 c=10, n_worst=5, egg_min_worst=5):
    X_tr, y_tr, X_te, y_te, y_test_raw = prepare_lagged_data(L, scaled_data)

    # Dynamically sized network
    model = nn.Sequential(
        nn.Linear(NUM_INPUTS * L, N_h),
        nn.ReLU(),
        nn.Linear(N_h, NUM_OUTPUTS)
    )
    num_dim = sum(p.numel() for p in model.parameters())
    criterion = nn.MSELoss()

    def cost_func(w_vec):
        vector_to_weights(w_vec, model)
        model.eval()
        with torch.no_grad():
            return criterion(model(X_tr), y_tr).item()

    mcoa = ModifiedCuckooOptimizationAlgorithm(
        cost_func=cost_func,
        n_var=num_dim,
        var_min=-w_bound,
        var_max=w_bound,
        n_pop_init=n_pop_init,
        n_max=n_max,
        egg_min=egg_min,
        egg_max=egg_max,
        alpha=alpha,
        p_kill=p_kill,
        n_clusters=n_clusters,
        max_iter=max_iter,
        seed=seed,
        c=c,
        n_worst=n_worst,
        egg_min_worst=egg_min_worst,
    )

    print(f"Number of trainable weights (MCOA search-space dimension): {num_dim}")
    best_w, best_mse, loss_history = mcoa.optimize(verbose=True)

    vector_to_weights(best_w, model)

    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_te).numpy()

    true_orig = y_test_raw * scaler.scale_[NUM_INPUTS:NUM_INPUTS + NUM_OUTPUTS] + scaler.mean_[NUM_INPUTS:NUM_INPUTS + NUM_OUTPUTS]
    pred_orig = preds_scaled * scaler.scale_[NUM_INPUTS:NUM_INPUTS + NUM_OUTPUTS] + scaler.mean_[NUM_INPUTS:NUM_INPUTS + NUM_OUTPUTS]

    mapes = []
    for i in range(NUM_OUTPUTS):
        denominator = np.abs(true_orig[:, i]) + 1e-8
        mape = np.mean(np.abs((true_orig[:, i] - pred_orig[:, i]) / denominator)) * 100
        mapes.append(mape)

    return np.mean(mapes), mapes, loss_history, true_orig, pred_orig

if __name__ == "__main__":
    avg_mape, variable_mapes, loss_history, true_orig, pred_orig = run_mcoa_nn(
        scaled_data, scaler,
        L=5, N_h=16,
        max_iter=300,
        n_pop_init=100,
        n_max=140,
        egg_min=40,
        egg_max=80,
        alpha=1.0,
        p_kill=0.10,
        n_clusters=3,
        w_bound=1.0,
        seed=42,
        c=1,
        n_worst=5,
        egg_min_worst=5,
    )
    def get_display_name(col):
        if col in ['BZ Cons', 'MF Cons']:
            return 'Benzene Concentration'
        return col

    display_labels = [get_display_name(col) for col in common_output_cols]

    print("\n=== MCOA NEURAL NETWORK RESULTS ===")
    print(f"Overall Mean MAPE: {avg_mape:.2f}%\n")
    print("Per-Variable Breakdown:")
    for label, mape in zip(display_labels, variable_mapes):
        print(f"  - {label}: {mape:.2f}%")

    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(loss_history) + 1), loss_history, color='#c0392b', linewidth=2, label='Best Training MSE (MCOA)')
    # plt.yscale('log')   # <-- REMOVED to make the plot linear
    plt.title('MCOA Training Convergence Curve', fontsize=14, fontweight='bold')
    plt.xlabel('Iteration (Generation)', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)   # adjusted label
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('mcoa_nn_convergence.png', dpi=150)
    plt.show()
    plt.close('all')
    fig, axes = plt.subplots(1, NUM_OUTPUTS, figsize=(5 * NUM_OUTPUTS, 4))
    if NUM_OUTPUTS == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        label = display_labels[i] if i < len(display_labels) else f"Output {i+1}"
        ax.scatter(true_orig[:, i], pred_orig[:, i], alpha=0.6, s=10)
        min_val = min(true_orig[:, i].min(), pred_orig[:, i].min())
        max_val = max(true_orig[:, i].max(), pred_orig[:, i].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
        ax.set_xlabel('True')
        ax.set_ylabel('Predicted')
        ax.set_title(f'{label}\nMAPE = {variable_mapes[i]:.2f}%')
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('mcoa_nn_scatter.png', dpi=150)
    plt.show()
    plt.close('all')

    bz_idx = None
    for i, col in enumerate(common_output_cols):
        if col in ['BZ Cons', 'MF Cons']:
            bz_idx = i
            break

    if bz_idx is not None:
        n_samples = min(10, len(true_orig))
        bz_table = pd.DataFrame({
            'Sample Index': np.arange(n_samples),
            'True Benzene Conc.': true_orig[:n_samples, bz_idx],
            'Predicted Benzene Conc.': pred_orig[:n_samples, bz_idx]
        })
        print("\n--- Benzene Concentration Predictions (first 10 test samples) ---")
        print(bz_table.to_string(index=False))

    for i in range(NUM_OUTPUTS):
        label = display_labels[i] if i < len(display_labels) else f"Output {i+1}"
        plt.figure(figsize=(10, 4))
        plt.plot(true_orig[:, i], label='True', linewidth=1.5, color='blue')
        plt.plot(pred_orig[:, i], label='Predicted', linewidth=1.5, linestyle='--', color='red')
        plt.xlabel('Test sample index')
        plt.ylabel(label)
        plt.title(f'{label} - True vs Predicted (Test Set)')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        safe_label = label.replace(' ', '_').replace('(', '').replace(')', '').replace('/', '_')
        fname = f'mcoa_nn_time_series_{safe_label}.png'
        plt.savefig(fname, dpi=150)
        plt.show()
        plt.close('all')