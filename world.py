"""
Train World Model + CEM (NO Isaac Lab needed!)
================================================
Just pure Python + PyTorch.

Run:
  python3 /home/guruubuntu/train_world_model.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os

# ============================================================
# CONFIG
# ============================================================

DATA_PATH   = "/home/guruubuntu/throw_data.npy"
MODEL_PATH  = "/home/guruubuntu/world_model.pt"
INV_PATH    = "/home/guruubuntu/inverse_model.pt"

MAX_DATA    = None     # FIX 1: use all 1500 throws

VEL_LIMITS  = np.array([2.62, 3.32, 4.54])  # j2, j3, j5
RELEASE_MIN = 0
RELEASE_MAX = 40

TARGET_MIN  = 0.5
TARGET_MAX  = 2.25

WM_HIDDEN   = 128
WM_LR       = 1e-3
WM_EPOCHS   = 1500
WM_BATCH    = 32

CEM_N       = 200
CEM_ELITE   = 0.2
CEM_ITERS   = 50
CEM_STD_MIN = 0.01

# ============================================================
# MODELS
# ============================================================

class WorldModel(nn.Module):
    def __init__(self, input_dim=10, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),    nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden//2), nn.ReLU(),
            nn.Linear(hidden//2, 1),
        )
        self.register_buffer('input_mean',  torch.zeros(input_dim))
        self.register_buffer('input_std',   torch.ones(input_dim))
        self.register_buffer('output_mean', torch.zeros(1))
        self.register_buffer('output_std',  torch.ones(1))

    def forward(self, x):
        return self.net((x - self.input_mean) / (self.input_std + 1e-8))

    def predict(self, action, release_step, joint_state):
        x = torch.tensor(
            np.concatenate([action, [release_step], joint_state]),
            dtype=torch.float32
        ).unsqueeze(0)
        with torch.no_grad():
            y = self.forward(x)
            return (y * self.output_std + self.output_mean).item()


class InverseModel(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 4), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)

    def predict(self, target_dist):
        x = torch.tensor([[target_dist]], dtype=torch.float32)
        with torch.no_grad():
            out = self.forward(x).numpy()[0]
        action       = out[:3] * VEL_LIMITS
        release_step = int(out[3] * (RELEASE_MAX - RELEASE_MIN) + RELEASE_MIN)
        return action, release_step


# ============================================================
# TRAINING
# ============================================================

def train_world_model(data):
    print(f"\n{'='*50}")
    print(f"Training World Model on {len(data)} throws...")
    print(f"{'='*50}")

    X = np.array([
        np.concatenate([d['action'], [d['release_step']], d['joint_state']])
        for d in data
    ], dtype=np.float32)
    Y = np.array([[d['landing_dist']] for d in data], dtype=np.float32)

    X_t = torch.tensor(X)
    Y_t = torch.tensor(Y)

    model = WorldModel(input_dim=10, hidden=WM_HIDDEN)
    model.input_mean  = X_t.mean(dim=0)
    model.input_std   = X_t.std(dim=0) + 1e-8
    model.output_mean = Y_t.mean(dim=0)
    model.output_std  = Y_t.std(dim=0) + 1e-8

    Y_norm    = (Y_t - model.output_mean) / (model.output_std + 1e-8)
    loader    = DataLoader(TensorDataset(X_t, Y_norm), batch_size=WM_BATCH, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=WM_LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=WM_EPOCHS)
    criterion = nn.MSELoss()

    best_loss  = np.inf
    best_state = None

    for epoch in range(WM_EPOCHS):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(loader)
        scheduler.step()

        if epoch_loss < best_loss:
            best_loss  = epoch_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 50 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(X_t) * model.output_std + model.output_mean
                mae  = torch.abs(pred - Y_t).mean().item()
            print(f"  Epoch {epoch:4d} | loss={epoch_loss:.6f} | MAE={mae:.4f}m")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred    = model(X_t) * model.output_std + model.output_mean
        mae     = torch.abs(pred - Y_t).mean().item()
        max_err = torch.abs(pred - Y_t).max().item()

    print(f"\nWorld Model done! MAE={mae:.4f}m  MaxErr={max_err:.4f}m")
    return model


def train_inverse_model(data):
    print(f"\nTraining Inverse Model...")

    X = np.array([[d['landing_dist']] for d in data], dtype=np.float32)
    Y = np.array([
        np.concatenate([
            d['action'] / VEL_LIMITS,
            [(d['release_step'] - RELEASE_MIN) / (RELEASE_MAX - RELEASE_MIN)]
        ])
        for d in data
    ], dtype=np.float32)

    X_t = torch.tensor(X)
    Y_t = torch.tensor(Y)

    model     = InverseModel(hidden=64)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    for epoch in range(300):
        optimizer.zero_grad()
        loss = criterion(model(X_t), Y_t)
        loss.backward()
        optimizer.step()
        if epoch % 100 == 0:
            print(f"  Inverse epoch {epoch}: loss={loss.item():.6f}")

    model.eval()
    print("Inverse Model done!")
    return model


# ============================================================
# CEM
# ============================================================

def cem_optimize(world_model, joint_state, target_dist,
                 initial_mean=None, initial_release=None):
    n_elite  = max(2, int(CEM_N * CEM_ELITE))
    mean_act = initial_mean.copy() if initial_mean is not None else np.zeros(3)
    std_act  = np.ones(3) * 0.5 if initial_mean is not None else VEL_LIMITS * 0.3
    mean_rel = float(initial_release) if initial_release else (RELEASE_MIN+RELEASE_MAX)/2
    std_rel  = float(RELEASE_MAX - RELEASE_MIN) / 4
    best_action = mean_act.copy(); best_release = int(mean_rel); best_reward = -np.inf

    for _ in range(CEM_ITERS):
        samples_act = np.clip(
            np.random.normal(mean_act, std_act, (CEM_N, 3)),
            -VEL_LIMITS, VEL_LIMITS
        )
        samples_rel = np.clip(
            np.random.normal(mean_rel, std_rel, CEM_N),
            RELEASE_MIN, RELEASE_MAX
        ).astype(int)

        rewards = np.array([
            -abs(world_model.predict(sa, sr, joint_state) - target_dist)
            for sa, sr in zip(samples_act, samples_rel)
        ])

        elite_idx = np.argsort(rewards)[-n_elite:]
        mean_act  = samples_act[elite_idx].mean(axis=0)
        std_act   = samples_act[elite_idx].std(axis=0) + 1e-5
        mean_rel  = samples_rel[elite_idx].mean()
        std_rel   = samples_rel[elite_idx].std() + 1e-5

        if rewards[elite_idx[-1]] > best_reward:
            best_reward  = rewards[elite_idx[-1]]
            best_action  = samples_act[elite_idx[-1]].copy()
            best_release = int(samples_rel[elite_idx[-1]])

        if std_act.max() < CEM_STD_MIN and std_rel < 1.0:
            break

    return best_action, best_release, best_reward


# ============================================================
# MAIN
# ============================================================

def main():
    # ── Load data ─────────────────────────────────────────
    if not os.path.exists(DATA_PATH):
        print(f"[ERROR] No data at {DATA_PATH}")
        return

    all_data = list(np.load(DATA_PATH, allow_pickle=True))
    print(f"Total throws available: {len(all_data)}")

    data = all_data[:MAX_DATA] if MAX_DATA else all_data
    print(f"Using: {len(data)} throws")

    dists = [d['landing_dist'] for d in data]
    print(f"Distance range: {min(dists):.3f}m to {max(dists):.3f}m")
    print(f"Mean: {np.mean(dists):.3f}m  Std: {np.std(dists):.3f}m")

    # ── Train ─────────────────────────────────────────────
    world_model   = train_world_model(data)
    inverse_model = train_inverse_model(data)

    torch.save(world_model.state_dict(),   MODEL_PATH)
    torch.save(inverse_model.state_dict(), INV_PATH)
    print(f"\nModels saved to {MODEL_PATH}")

    # ── CEM ───────────────────────────────────────────────
    print(f"\n{'='*50}")
    print("CEM optimization (no simulation needed!)...")
    print(f"{'='*50}")

    joint_state = np.mean([d['joint_state'] for d in data], axis=0)
    print(f"Reference joint state: {np.round(joint_state, 3)}")

    # FIX 2: save results properly using pickle
    results = []
    for target in np.arange(TARGET_MIN, TARGET_MAX + 0.1, 0.25):
        warm_act, warm_rel = inverse_model.predict(target)
        best_action, best_release, _ = cem_optimize(
            world_model, joint_state, target,
            initial_mean=warm_act, initial_release=warm_rel
        )
        pred = world_model.predict(best_action, best_release, joint_state)
        err  = abs(pred - target)
        results.append({
            'target'       : round(target, 2),
            'action'       : best_action,
            'release_step' : best_release,
            'pred_landing' : round(pred, 4),
            'pred_error'   : round(err, 4)
        })
        print(f"target={target:.2f}m → "
              f"vel={np.round(best_action,2)} "
              f"rel={best_release} "
              f"pred={pred:.3f}m "
              f"err={err:.3f}m")

    # ── Summary ───────────────────────────────────────────
    pred_errors = [r['pred_error'] for r in results]
    print(f"\n{'='*50}")
    print(f"Summary (MAX_DATA={MAX_DATA}):")
    print(f"  Mean pred error : {np.mean(pred_errors):.4f}m")
    print(f"  Max pred error  : {max(pred_errors):.4f}m")
    within_10cm = sum(1 for e in pred_errors if e <= 0.10)
    print(f"  Within 10cm     : {within_10cm}/{len(pred_errors)} targets")
    print(f"{'='*50}")

    # FIX 2: save as pickle not np.save
    np.save(
        "/home/guruubuntu/action_table.npy",
        np.array(results, dtype=object),
        allow_pickle=True
    )
    print("Action table saved to /home/guruubuntu/action_table.npy")


if __name__ == "__main__":
    main()