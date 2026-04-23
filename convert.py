"""
convert_action_table.py
=======================
Run with your SYSTEM Python (NOT Isaac Sim's python):

    python3 convert_action_table.py

Converts action_table.npy (saved with new numpy) into:
  - action_table.pkl   (plain pickle, numpy-version-independent)
  - action_table.json  (human-readable backup)

Isaac Sim's eval script then loads action_table.pkl safely.
"""

import numpy as np
import pickle
import json

SRC  = "/home/guruubuntu/action_table.npy"
DST_PKL  = "/home/guruubuntu/action_table.pkl"
DST_JSON = "/home/guruubuntu/action_table.json"

print(f"Loading {SRC} ...")
raw = np.load(SRC, allow_pickle=True)
entries = list(raw)

print(f"  {len(entries)} entries found")

# ── Normalise each entry to plain Python types ──────────────────────────────
clean = []
for e in entries:
    d = dict(e.item()) if hasattr(e, 'item') else dict(e)
    clean.append({
        'target'       : float(d['target']),
        'action'       : [float(v) for v in d['action']],
        'release_step' : int(d['release_step']),
        'pred_landing' : float(d['pred_landing']),
        'pred_error'   : float(d['pred_error']),
    })

# ── Save as plain pickle ────────────────────────────────────────────────────
with open(DST_PKL, 'wb') as f:
    pickle.dump(clean, f, protocol=2)   # protocol=2 = widest compatibility
print(f"Saved pickle → {DST_PKL}")

# ── Save as JSON (human-readable backup) ───────────────────────────────────
with open(DST_JSON, 'w') as f:
    json.dump(clean, f, indent=2)
print(f"Saved JSON   → {DST_JSON}")

print("\nSample entry:")
for k, v in clean[0].items():
    print(f"  {k}: {v}")

print("\nDone! Now run evaluate_cem.py inside Isaac Sim.")