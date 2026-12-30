import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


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

file_path = 'Data.xlsx'
xls = pd.ExcelFile(file_path)

input_keywords = [
    'Feed Valve',               # ← corrected: now includes Feed Valve
    'Top Product Valve',
    'Bottom Product Valve',
    'Feed Temp',
    'Q Con',
    'Q Reb',
    'Reflux Rate'
]

output_keywords = [
    'Top Temp',
    'Bottom Temp',
    'BZ Cons',
    'Top Press'
]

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

# Convert to sorted lists for consistent order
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


def run_gradient_nn(scaled_data, scaler,
                     L=5, N_h=16,
                     epochs=300, lr=1e-3, weight_decay=0.0, seed=42):
    """Train the SAME architecture used by the COA/MCOA scripts with
    standard backprop (Adam), for a like-for-like comparison."""
    torch.manual_seed(seed)

    X_tr, y_tr, X_te, y_te, y_test_raw = prepare_lagged_data(L, scaled_data)

    model = nn.Sequential(
        nn.Linear(NUM_INPUTS * L, N_h),
        nn.ReLU(),
        nn.Linear(N_h, NUM_OUTPUTS)
    )
    num_dim = sum(p.numel() for p in model.parameters())
    print(f"Number of trainable weights: {num_dim}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    loss_history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        preds = model(X_tr)
        loss = criterion(preds, y_tr)
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

        if epoch % 50 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{epochs}  |  Train MSE: {loss.item():.6f}")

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
    avg_mape, variable_mapes, loss_history, true_orig, pred_orig = run_gradient_nn(
        scaled_data, scaler,
        L=5, N_h=16,
        epochs=300,
        lr=1e-3,
        weight_decay=0.0,
        seed=42,
    )

    def get_display_name(col):
        if col == 'BZ Cons':
            return 'Benzene Concentration'
        return col

    display_labels = [get_display_name(col) for col in common_output_cols]

    print("\n=== GRADIENT-BASED (ADAM) NEURAL NETWORK RESULTS ===")
    print(f"Overall Mean MAPE: {avg_mape:.2f}%\n")
    print("Per-Variable Breakdown:")
    for i, mape in enumerate(variable_mapes):
        label = display_labels[i] if i < len(display_labels) else f"Output {i+1}"
        print(f"  - {label}: {mape:.2f}%")

    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(loss_history) + 1), loss_history, color='#2ca02c', linewidth=2, label='Training MSE (Adam)')
    plt.yscale('log')
    plt.title('Gradient-Based (Adam) Training Convergence Curve', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE - Log Scale)', fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('gradient_nn_convergence.png', dpi=150)
    plt.show()
    plt.close('all')

    fig, axes = plt.subplots(1, NUM_OUTPUTS, figsize=(5*NUM_OUTPUTS, 4))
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
    plt.savefig('gradient_nn_scatter.png', dpi=150)
    plt.show()
    plt.close('all')

    BZ_idx = None
    for i, col in enumerate(common_output_cols):
        if col == 'BZ Cons':
            BZ_idx = i
            break

    if BZ_idx is not None:
        n_samples = min(10, len(true_orig))
        BZ_table = pd.DataFrame({
            'Sample Index': np.arange(n_samples),
            'True Benzene Conc.': true_orig[:n_samples, BZ_idx],
            'Predicted Benzene Conc.': pred_orig[:n_samples, BZ_idx]
        })
        print("\n--- Benzene Concentration Predictions (first 10 test samples) ---")
        print(BZ_table.to_string(index=False))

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
        fname = f'gradient_nn_time_series_{safe_label}.png'
        plt.savefig(fname, dpi=150)
        plt.show()
        plt.close('all')