#!/usr/bin/env python3
# =========================================================
# Model  223: Educational Outcome Classifier 23
# Domain : Education & HR
# File   : educational_outcome_classifier_23.onnx
# Output : outcome_score
# =========================================================
# Classifies learner outcome quality using five educational performance indicators (variant 23).
#
# Input features (shape [1, 5]):
#   [0] performance_score              — Overall performance metric 0–1
#   [1] engagement_score               — Learner engagement 0–1
#   [2] attendance_rate                — Attendance rate 0–1
#   [3] assignment_quality             — Assignment quality 0–1
#   [4] assessment_score               — Assessment score normalised
#
# Score < 0.5 → BELOW STANDARD ⚠️
# Score ≥ 0.5 → MEETS STANDARD ✅
#
# Run : py run_educational_outcome_classifier_23.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "educational_outcome_classifier_23.onnx")

print(f"\nLoading educational_outcome_classifier_23.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "MEETS STANDARD ✅" if score >= 0.5 else "BELOW STANDARD ⚠️"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Educational Outcome Classifier 23 — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "High achiever", "values": [0.9, 0.9, 1.0, 0.9, 0.9], "expected": "MEETS STANDARD"},
    {"label": "Low achiever", "values": [0.3, 0.3, 0.6, 0.3, 0.3], "expected": "BELOW STANDARD"},
    {"label": "Average", "values": [0.6, 0.6, 0.8, 0.6, 0.6], "expected": "MEETS STANDARD"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: performance_score, engagement_score, attendance_rate, assignment_quality, assessment_score\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
