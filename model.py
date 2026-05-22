"""
AI-Based Crop Recommendation System — Machine Learning Module
=============================================================
Features:
  - Synthetic dataset generation (realistic agronomic ranges)
  - RandomForestClassifier training
  - Accuracy reporting
  - predict_crop() prediction function
  - Rule-based profitability assessment
  - Model persistence via joblib
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib
import os


# ─────────────────────────────────────────────
# 1. DATASET GENERATION
# ─────────────────────────────────────────────

def generate_dataset(n_samples: int = 2200, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic crop dataset with realistic agronomic parameter ranges.

    Crops and their approximate ideal growing conditions:
      N   – Nitrogen content in soil (kg/ha)
      P   – Phosphorus content in soil (kg/ha)
      K   – Potassium content in soil (kg/ha)
      temperature – °C
      humidity    – % relative humidity
      ph          – soil pH
      rainfall    – mm per year
    """
    rng = np.random.default_rng(random_state)

    # (crop, N_mean, P_mean, K_mean, temp_mean, humidity_mean, ph_mean, rainfall_mean)
    # Standard deviations are set per-feature below.
    crop_profiles = {
        "rice":        (80,  45,  40,  23,  82,  6.5,  200),
        "wheat":       (60,  40,  35,  20,  65,  6.8,   80),
        "maize":       (75,  48,  38,  22,  65,  6.5,   90),
        "millet":      (20,  25,  30,  27,  55,  6.2,   40),
        "chickpea":    (40,  67,  79,  18,  16,  7.2,   80),
        "lentil":      (18,  68,  19,  24,  65,  6.9,   45),
        "pomegranate": (18,  18,  40,  22,  90,  6.5,  110),
        "banana":      (100, 82,  50,  27,  80,  5.8,  105),
        "mango":       (20,  27,  30,  31,  50,  6.2,   90),
        "grapes":      (23,  132, 200, 23,  81,  6.0,   65),
        "watermelon":  (99,  17,  50,  25,  85,  6.5,   50),
        "cotton":      (118, 46,  20,  26,  79,  6.8,   80),
        "jute":        (78,  46,  40,  25,  80,  6.4,  175),
        "coffee":      (101, 28,  29,  25,  58,  6.2,  158),
    }

    # Per-feature noise std-devs
    std = {
        "N": 15, "P": 12, "K": 12,
        "temperature": 2.5, "humidity": 5,
        "ph": 0.4, "rainfall": 25,
    }

    samples_per_crop = n_samples // len(crop_profiles)
    rows = []

    for crop, (n_m, p_m, k_m, t_m, h_m, ph_m, r_m) in crop_profiles.items():
        n = samples_per_crop
        rows.append(pd.DataFrame({
            "N":           rng.normal(n_m,  std["N"],           n).clip(0, 140),
            "P":           rng.normal(p_m,  std["P"],           n).clip(5, 145),
            "K":           rng.normal(k_m,  std["K"],           n).clip(5, 205),
            "temperature": rng.normal(t_m,  std["temperature"], n).clip(8, 43),
            "humidity":    rng.normal(h_m,  std["humidity"],    n).clip(14, 100),
            "ph":          rng.normal(ph_m, std["ph"],          n).clip(3.5, 9.0),
            "rainfall":    rng.normal(r_m,  std["rainfall"],    n).clip(20, 300),
            "label":       crop,
        }))

    df = pd.DataFrame(pd.concat(rows, ignore_index=True))
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    """
    Encode the target label and separate features from target.
    Returns X (numpy array), y (encoded int array), and the fitted LabelEncoder.
    """
    le = LabelEncoder()
    X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]].values
    y = le.fit_transform(df["label"].values)
    return X, y, le


# ─────────────────────────────────────────────
# 3. MODEL TRAINING
# ─────────────────────────────────────────────

def train_model(X, y, random_state: int = 42):
    """
    Split data, train a RandomForestClassifier, and return model + split data.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,       # number of trees
        max_depth=None,         # grow full trees
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,              # use all CPU cores
    )
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# 4. EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, label_encoder):
    """Print accuracy and a per-class classification report."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("=" * 55)
    print(f"  Model Accuracy : {acc * 100:.2f}%")
    print("=" * 55)
    print("\nDetailed Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_
    ))
    return acc


# ─────────────────────────────────────────────
# 5. PROFITABILITY LOGIC (rule-based)
# ─────────────────────────────────────────────

# Maps each crop to a base profit tier and context-aware rule.
_PROFIT_RULES = {
    "rice": {
        "base": "High",
        "rule": lambda rainfall, **_: (
            ("High",   "Rice thrives in high rainfall (>150 mm); excellent market demand.")
            if rainfall > 150 else
            ("Medium", "Rice can grow here but may need irrigation; moderate profit expected.")
        ),
    },
    "wheat": {
        "base": "Medium",
        "rule": lambda **_: (
            "Medium", "Wheat is a stable staple crop with consistent medium-level returns."
        ),
    },
    "millet": {
        "base": "Medium",
        "rule": lambda rainfall, **_: (
            ("High",   "Millet excels in low-rainfall regions with minimal input costs — strong margins.")
            if rainfall < 60 else
            ("Medium", "Millet is resilient; moderate profit under normal rainfall conditions.")
        ),
    },
    "maize": {
        "base": "Medium",
        "rule": lambda **_: (
            "Medium", "Maize is versatile (food, feed, ethanol) with reliable medium profits."
        ),
    },
    "chickpea": {
        "base": "Medium",
        "rule": lambda **_: (
            "Medium", "Chickpea has growing export demand; medium to high profit potential."
        ),
    },
    "lentil": {
        "base": "Medium",
        "rule": lambda **_: (
            "Medium", "Lentil is drought-tolerant and nutritious; steady medium profit."
        ),
    },
    "pomegranate": {
        "base": "High",
        "rule": lambda **_: (
            "High", "Pomegranate fetches premium prices in domestic and export markets."
        ),
    },
    "banana": {
        "base": "High",
        "rule": lambda **_: (
            "High", "Banana has year-round demand; high profit with proper irrigation."
        ),
    },
    "mango": {
        "base": "High",
        "rule": lambda **_: (
            "High", "Mango is a high-value export fruit with strong seasonal profits."
        ),
    },
    "grapes": {
        "base": "High",
        "rule": lambda **_: (
            "High", "Grapes yield high revenue through fresh market and wine production."
        ),
    },
    "watermelon": {
        "base": "Medium",
        "rule": lambda **_: (
            "Medium", "Watermelon has good summer demand; medium profit with low input costs."
        ),
    },
    "cotton": {
        "base": "High",
        "rule": lambda **_: (
            "High", "Cotton is a major cash crop with strong textile-industry demand."
        ),
    },
    "jute": {
        "base": "Low",
        "rule": lambda **_: (
            "Low", "Jute has declining industrial demand; modest profit margins."
        ),
    },
    "coffee": {
        "base": "High",
        "rule": lambda **_: (
            "High", "Coffee commands premium prices globally; high profit for quality produce."
        ),
    },
}

def get_profitability(crop: str, rainfall: float) -> dict:
    """
    Return a dict with keys: crop, profit_level, explanation.
    Falls back to a generic Medium tier for unknown crops.
    """
    rule_entry = _PROFIT_RULES.get(crop)
    if rule_entry is None:
        return {
            "crop": crop,
            "profit_level": "Medium",
            "explanation": f"No specific profitability rule for '{crop}'; estimated medium profit.",
        }

    profit_level, explanation = rule_entry["rule"](rainfall=rainfall)
    return {
        "crop": crop,
        "profit_level": profit_level,
        "explanation": explanation,
    }


# ─────────────────────────────────────────────
# 6. PREDICTION FUNCTION
# ─────────────────────────────────────────────

# Module-level cache so we load the model only once per process.
_model_cache: dict = {}

def _get_model_and_encoder(model_path: str = "crop_model.pkl",
                            encoder_path: str = "label_encoder.pkl"):
    """Load (or return cached) model + label encoder."""
    if "model" not in _model_cache:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file '{model_path}' not found. Run main() first to train and save."
            )
        _model_cache["model"]   = joblib.load(model_path)
        _model_cache["encoder"] = joblib.load(encoder_path)
    return _model_cache["model"], _model_cache["encoder"]


def predict_crop(N: float, P: float, K: float,
                 temperature: float, humidity: float,
                 ph: float, rainfall: float) -> dict:
    """
    Predict the best crop for the given soil/climate parameters.

    Parameters
    ----------
    N           : Nitrogen content (kg/ha)
    P           : Phosphorus content (kg/ha)
    K           : Potassium content (kg/ha)
    temperature : Average temperature (°C)
    humidity    : Relative humidity (%)
    ph          : Soil pH
    rainfall    : Annual rainfall (mm)

    Returns
    -------
    dict with keys: crop, profit_level, explanation, probabilities (top-3)
    """
    model, le = _get_model_and_encoder()

    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    pred_idx  = model.predict(features)[0]
    crop_name = le.inverse_transform([pred_idx])[0]

    # Top-3 class probabilities for transparency
    proba      = model.predict_proba(features)[0]
    top3_idx   = np.argsort(proba)[::-1][:3]
    top3       = {le.inverse_transform([i])[0]: round(float(proba[i]), 4)
                  for i in top3_idx}

    profitability = get_profitability(crop_name, rainfall)

    return {
        "crop":          crop_name,
        "profit_level":  profitability["profit_level"],
        "explanation":   profitability["explanation"],
        "probabilities": top3,
    }


# ─────────────────────────────────────────────
# 7. SAVE / LOAD HELPERS
# ─────────────────────────────────────────────

def save_model(model, label_encoder,
               model_path: str = "crop_model.pkl",
               encoder_path: str = "label_encoder.pkl"):
    """Persist the trained model and encoder to disk."""
    joblib.dump(model,         model_path)
    joblib.dump(label_encoder, encoder_path)
    print(f"\nModel   saved → {model_path}")
    print(f"Encoder saved → {encoder_path}")


# ─────────────────────────────────────────────
# 8. MAIN — tie everything together
# ─────────────────────────────────────────────

def main():
    print("\n── Step 1: Generating synthetic dataset ──")
    df = generate_dataset(n_samples=2200)
    df.to_csv("crop_data.csv", index=False)
    print(f"  Dataset shape : {df.shape}")
    print(f"  Crops         : {sorted(df['label'].unique())}")
    print(df.describe().round(2))

    print("\n── Step 2: Preprocessing ──")
    X, y, le = preprocess(df)
    print(f"  Feature matrix : {X.shape}")
    print(f"  Classes        : {list(le.classes_)}")

    print("\n── Step 3: Training RandomForestClassifier ──")
    model, X_train, X_test, y_train, y_test = train_model(X, y)
    print(f"  Training samples : {X_train.shape[0]}")
    print(f"  Test samples     : {X_test.shape[0]}")

    print("\n── Step 4: Evaluation ──")
    evaluate_model(model, X_test, y_test, le)

    print("\n── Step 5: Saving model ──")
    save_model(model, le)

    # Warm-up the in-process cache before demo predictions
    _model_cache["model"]   = model
    _model_cache["encoder"] = le

    print("\n── Step 6: Sample predictions ──")
    test_cases = [
        # (N,  P,  K,  temp, humidity, ph,  rainfall, note)
        (90,  42,  43,  23,   82,  6.5, 210, "High-rainfall paddy conditions"),
        (60,  40,  35,  18,   65,  6.8,  75, "Cooler climate, moderate rainfall"),
        (20,  25,  30,  28,   55,  6.2,  38, "Dry-land, low N, low rainfall"),
        (100, 82,  50,  27,   80,  5.8, 110, "Tropical, high N"),
    ]

    for N, P, K, temp, hum, ph, rain, note in test_cases:
        result = predict_crop(N, P, K, temp, hum, ph, rain)
        print(f"\n  [{note}]")
        print(f"    Inputs       : N={N}, P={P}, K={K}, Temp={temp}°C, "
              f"Humidity={hum}%, pH={ph}, Rainfall={rain}mm")
        print(f"    Recommended  : {result['crop'].upper()}")
        print(f"    Profit Level : {result['profit_level']}")
        print(f"    Explanation  : {result['explanation']}")
        print(f"    Top-3 Probs  : {result['probabilities']}")

    print("\n✅  All steps complete.\n")


if __name__ == "__main__":
    main()
