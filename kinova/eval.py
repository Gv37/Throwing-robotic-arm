"""
Plot SAC training curves from results CSV.

Usage:
    python eval_plot.py --csv ~/kinova_reach/sac_throw_logs/<run>/results.csv
    python eval_plot.py --csv ~/kinova_reach/sac_parallel_logs/<run>/results.csv
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import csv
import os

SUCCESS_THRESH = 0.10
MIN_RELEASE_STEP = 0
MAX_RELEASE_STEP = 60

parser = argparse.ArgumentParser()
parser.add_argument("--csv", type=str, required=True, help="Path to results CSV")
parser.add_argument("--window", type=int, default=50, help="Rolling average window")
parser.add_argument("--save", action="store_true", help="Save plots as PNG instead of showing")
args = parser.parse_args()

# ---- Load CSV ----
episodes, errors, successes, sr_50, rewards, swings, releases = [], [], [], [], [], [], []

with open(args.csv, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        try:
            episodes.append(int(row.get("episode", row.get("ep", 0))))
            errors.append(float(row.get("error_m", row.get("mean_err", 0))))
            rewards.append(float(row.get("reward", row.get("mean_rew", 0))))

            if "success" in row:
                successes.append(int(row["success"]))
            else:
                successes.append(1 if errors[-1] < SUCCESS_THRESH else 0)

            if "sr_50" in row:
                sr_50.append(float(row["sr_50"]))
            elif "sr" in row:
                sr_50.append(float(row["sr"]))
            elif "success_rate_50" in row:
                sr_50.append(float(row["success_rate_50"]))
            else:
                sr_50.append(0.0)

            if "swing_speed" in row:
                swings.append(float(row["swing_speed"]))
            else:
                swings.append(0.0)

            if "release_step" in row:
                releases.append(int(row["release_step"]))
            else:
                releases.append(0)
        except (ValueError, KeyError):
            continue

episodes = np.array(episodes)
errors = np.array(errors)
successes = np.array(successes)
sr_50 = np.array(sr_50)
rewards = np.array(rewards)
swings = np.array(swings)
releases = np.array(releases)

# ---- Rolling average ----
def rolling_avg(arr, w):
    out = np.full_like(arr, np.nan, dtype=float)
    for i in range(len(arr)):
        start = max(0, i - w + 1)
        window = arr[start:i+1]
        if len(window) > 0:
            out[i] = np.mean(window)
    return out

err_roll = rolling_avg(errors, args.window)
rew_roll = rolling_avg(rewards, args.window)
swing_roll = rolling_avg(swings, args.window)
rel_roll = rolling_avg(releases.astype(float), args.window)

# ---- Summary ----
total_success = int(successes.sum())
best_error = errors.min()
avg_last100 = np.mean(errors[-100:]) if len(errors) >= 100 else np.mean(errors)
peak_sr = sr_50.max() * 100
succ_idx = np.where(successes == 1)[0]
succ_errors = errors[succ_idx] if len(succ_idx) > 0 else np.array([])
succ_swings = swings[succ_idx] if len(succ_idx) > 0 else np.array([])
succ_releases = releases[succ_idx] if len(succ_idx) > 0 else np.array([])

print(f"\n{'='*60}")
print(f"SAC Throw Training Summary")
print(f"{'='*60}")
print(f"  CSV:            {args.csv}")
print(f"  Total episodes: {len(episodes)}")
print(f"  Total success:  {total_success} ({100*total_success/max(1,len(episodes)):.1f}%)")
print(f"  Best error:     {best_error:.4f}m")
print(f"  Avg error (last 100): {avg_last100:.3f}m")
print(f"  Peak SR: {peak_sr:.1f}%")
print(f"  Reward range: [{rewards.min():.2f}, {rewards.max():.2f}]")
if len(succ_idx) > 0:
    print(f"  Successful throws ({len(succ_idx)}):")
    print(f"    Avg error: {succ_errors.mean():.4f}m")
print(f"{'='*60}\n")

# ---- Plot ----
has_swings = np.any(swings != 0)
has_releases = np.any(releases != 0)
n_plots = 3 + int(has_swings) + int(has_releases)

fig, axes = plt.subplots(n_plots, 1, figsize=(12, 4 * n_plots), sharex=True)
fig.suptitle(f"SAC Throw — {len(episodes)} eps | {total_success} successes | best={best_error:.3f}m",
             fontsize=14, fontweight="bold")
plot_idx = 0

# 1. Reward — FULL RANGE
ax = axes[plot_idx]; plot_idx += 1
ax.scatter(episodes, rewards, s=2, alpha=0.15, color="gray", label="Per-episode")
ax.plot(episodes, rew_roll, color="#534AB7", linewidth=2, label=f"Rolling avg ({args.window})")
if len(succ_idx) > 0:
    ax.scatter(episodes[succ_idx], rewards[succ_idx], s=20, color="#1D9E75", zorder=5, label="Success")
ax.axhline(y=0, color="black", linestyle="-", alpha=0.3)
ax.set_ylabel("Reward")
rew_min = max(rewards.min(), -25)
rew_max = min(rewards.max() + 1, 12)
ax.set_ylim(rew_min - 1, rew_max)
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.2)

# 2. Error
ax = axes[plot_idx]; plot_idx += 1
ax.scatter(episodes, np.clip(errors, 0, 5), s=2, alpha=0.15, color="gray", label="Per-episode")
ax.plot(episodes, np.clip(err_roll, 0, 5), color="#378ADD", linewidth=2, label=f"Rolling avg ({args.window})")
if len(succ_idx) > 0:
    ax.scatter(episodes[succ_idx], errors[succ_idx], s=20, color="#1D9E75", zorder=5, label="Success")
ax.axhline(y=SUCCESS_THRESH, color="red", linestyle="--", alpha=0.5, label=f"Threshold ({SUCCESS_THRESH}m)")
ax.set_ylabel("Landing error (m)")
ax.set_ylim(0, min(5, np.percentile(errors, 95) * 1.5))
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.2)

# 3. Success rate
ax = axes[plot_idx]; plot_idx += 1
ax.fill_between(episodes, sr_50 * 100, alpha=0.15, color="#1D9E75")
ax.plot(episodes, sr_50 * 100, color="#1D9E75", linewidth=2)
ax.set_ylabel("Success rate (%)")
ax.set_ylim(0, max(15, peak_sr * 1.3))
ax.grid(alpha=0.2)

# 4. Swing speed
if has_swings:
    ax = axes[plot_idx]; plot_idx += 1
    ax.scatter(episodes, swings, s=2, alpha=0.15, color="gray")
    ax.plot(episodes, swing_roll, color="#D85A30", linewidth=2, label=f"Rolling avg ({args.window})")
    if len(succ_idx) > 0 and succ_swings.any():
        ax.scatter(episodes[succ_idx], succ_swings, s=20, color="#1D9E75", zorder=5, label="Success")
    ax.axhline(y=0, color="black", linestyle="-", alpha=0.2)
    ax.set_ylabel("Swing speed (rad/s)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.2)

# 5. Release step
if has_releases:
    ax = axes[plot_idx]; plot_idx += 1
    ax.scatter(episodes, releases, s=2, alpha=0.15, color="gray")
    ax.plot(episodes, rel_roll, color="#7F77DD", linewidth=2, label=f"Rolling avg ({args.window})")
    if len(succ_idx) > 0 and succ_releases.any():
        ax.scatter(episodes[succ_idx], succ_releases, s=20, color="#1D9E75", zorder=5, label="Success")
    ax.set_ylabel("Release step")
    ax.set_ylim(0, MAX_RELEASE_STEP + 5)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.2)

axes[-1].set_xlabel("Episode")
plt.tight_layout()

if args.save:
    out_path = os.path.splitext(args.csv)[0] + "_curves.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {out_path}")
else:
    plt.show()

# ---- Success distribution ----
if len(succ_idx) >= 3:
    fig2, axes2 = plt.subplots(1, 3, figsize=(12, 4))
    fig2.suptitle(f"Successful throws (n={len(succ_idx)})", fontsize=13, fontweight="bold")
    axes2[0].hist(succ_errors, bins=15, color="#1D9E75", alpha=0.7, edgecolor="white")
    axes2[0].set_xlabel("Error (m)"); axes2[0].set_ylabel("Count")
    axes2[0].set_title("Error distribution")
    if succ_swings.any():
        axes2[1].hist(succ_swings, bins=15, color="#D85A30", alpha=0.7, edgecolor="white")
        axes2[1].set_xlabel("Swing speed (rad/s)")
        axes2[1].set_title("Swing speed distribution")
    if succ_releases.any():
        axes2[2].hist(succ_releases, bins=range(MIN_RELEASE_STEP, MAX_RELEASE_STEP+2),
                      color="#7F77DD", alpha=0.7, edgecolor="white")
        axes2[2].set_xlabel("Release step")
        axes2[2].set_title("Release step distribution")
    plt.tight_layout()
    if args.save:
        out_path2 = os.path.splitext(args.csv)[0] + "_success_dist.png"
        plt.savefig(out_path2, dpi=150, bbox_inches="tight")
        print(f"Saved → {out_path2}")
    else:
        plt.show()