import os
import glob
import numpy as np
import lightgbm as lgb
import thrember

# ======================================
# Configuration
# ======================================

SCAN_PATH = "/home/lab/embertrainning/Mal/extracted"

MODELS = {
    "PE":      "models/EMBER2024_PE.model",
    "WIN32":   "models/EMBER2024_Win32.model",
    "WIN64":   "models/EMBER2024_Win64.model",
    "ALL":     "models/EMBER2024_all.model",
}

MALWARE_THRESHOLD = 0.70
SUSPICIOUS_THRESHOLD = 0.40

# ======================================
# Load Models
# ======================================

loaded_models = {}

print("Loading models...")

for name, path in MODELS.items():
    loaded_models[name] = lgb.Booster(model_file=path)
    print(f"Loaded {name}")

print()

# ======================================
# Feature Extractor
# ======================================

extractor = thrember.PEFeatureExtractor()

# ======================================
# Collect Files
# ======================================

files = glob.glob(os.path.join(SCAN_PATH, "*"))

files = [
    f for f in files
    if f.lower().endswith((".exe", ".dll"))
]

print("Found", len(files), "executable files")
print()

# ======================================
# Scan
# ======================================

detected = 0
suspicious = 0
clean = 0

results = []

for file in sorted(files):

    try:

        with open(file, "rb") as f:
            data = f.read()

        features = extractor.feature_vector(data)

        x = np.array([features], dtype=np.float32)

        scores = {}

        for model_name, model in loaded_models.items():
            scores[model_name] = float(model.predict(x)[0])

        final_score = sum(scores.values()) / len(scores)

        if final_score >= MALWARE_THRESHOLD:
            verdict = "Malware"
            detected += 1

        elif final_score >= SUSPICIOUS_THRESHOLD:
            verdict = "Suspicious"
            suspicious += 1

        else:
            verdict = "Clean"
            clean += 1

        results.append(
            (
                os.path.basename(file),
                scores["PE"],
                scores["WIN32"],
                scores["WIN64"],
                scores["ALL"],
                final_score,
                verdict
            )
        )

        print("=" * 100)

        print("File:", os.path.basename(file))

        print(f"PE      : {scores['PE']:.6f}")
        print(f"WIN32   : {scores['WIN32']:.6f}")
        print(f"WIN64   : {scores['WIN64']:.6f}")
        print(f"ALL     : {scores['ALL']:.6f}")

        print(f"Ensemble: {final_score:.6f}")

        print("Verdict :", verdict)

        print()

    except Exception as e:

        print(f"{os.path.basename(file)} -> ERROR: {e}")

# ======================================
# Summary
# ======================================

print()
print("=" * 100)
print("SUMMARY")
print("=" * 100)

for r in results:

    print(
        f"{r[0]:60}"
        f"{r[5]:.6f}   "
        f"{r[6]}"
    )

print()
print("Total      :", len(results))
print("Malware    :", detected)
print("Suspicious :", suspicious)
print("Clean      :", clean)