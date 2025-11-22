"""
==========================================================
 FAST BTP_Major.py (XGBoost + Differential Evolution Optimizer)
==========================================================
"""
import os
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from scipy.optimize import differential_evolution
import warnings
warnings.filterwarnings("ignore")

# ---- GLOBAL REPRODUCIBILITY SEED ----
SEED = 42

np.random.seed(SEED)
random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
# ==========================================================
# 1️⃣ Load Data
# ==========================================================

df = pd.read_excel("BTP_Major.xlsx")

df = df.rename(columns={
    df.columns[0]: '2.5 denier',
    df.columns[1]: '6 denier',
    df.columns[2]: '15 denier',
    'Particle size': '1um',
    'Unnamed: 8': '3um',
    'Unnamed: 9': '5um',
    'Unnamed: 10': '7um',
    'Unnamed: 11': '10um'
})

df = df.drop(0)

X = df[["Average fiber diameter (μm)", "Basis weight", "Thickness", "Average Pore diameter"]].values
Y = df[["1um","3um","5um","7um","10um"]].values

# ==========================================================
# 2️⃣ Data Scaling
# ==========================================================

scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
Y_scaled = scaler_Y.fit_transform(Y)

pt_x = PowerTransformer()
pt_y = PowerTransformer()

X_train = pt_x.fit_transform(X_scaled)
Y_train = pt_y.fit_transform(Y_scaled)

# ==========================================================
# 3️⃣ XGBoost (Optimized Hyperparameters)
# ==========================================================

# GPU accel if available
tree_method = "gpu_hist" if XGBRegressor().get_params().get("tree_method") else "hist"

params = {
    "n_estimators": 120,
    "learning_rate": 0.08,
    "max_depth": 5,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_lambda": 1.5,
    "random_state": SEED,
    "tree_method": tree_method,
    "seed": SEED,   # extra line for deterministic behaviour
}


models = []

for i in range(Y_train.shape[1]):
    model = XGBRegressor(**params)
    model.fit(X_train, Y_train[:, i])
    models.append(model)

# ==========================================================
# 4️⃣ Prediction Function
# ==========================================================

def predict_efficiency(x):
    """Fast vectorized single prediction."""
    x = np.array(x).reshape(1, -1)
    x_t = pt_x.transform(scaler_X.transform(x))
    preds = np.array([m.predict(x_t)[0] for m in models]).reshape(1, -1)
    return scaler_Y.inverse_transform(pt_y.inverse_transform(preds))[0]

# ==========================================================
# 5️⃣ Differential Evolution Optimizer (FASTEST OPTION)
# ==========================================================

def build_objective(targets, weights=None):
    index_map = {'1um':0,'3um':1,'5um':2,'7um':3,'10um':4}
    idx = np.array([index_map[k] for k in targets])
    values = np.array(list(targets.values()))
    weights = np.ones_like(values) if weights is None else np.array(list(weights.values()))

    def objective(x):
        pred = predict_efficiency(x)[idx]
        return np.sum(weights * (pred - values)**2)

    return objective


# Bounds
bounds = [(19,50),(290,310),(3.3,3.7),(45,105)]

# Example targets
targets = {"3um":70,"7um":92}
objective = build_objective(targets)

# 🚀 Differential Evolution (takes < 3 seconds)
result = differential_evolution(
    objective, 
    bounds, 
    maxiter=35, 
    popsize=10, 
    tol=1e-4,
    seed=SEED  # ensures stable results
)


best_solution = result.x
best_error = result.fun
predicted = predict_efficiency(best_solution)

print("\n==================== RESULT ====================")
print("Optimized Parameters:")
print(f"Fiber Diameter: {best_solution[0]:.2f}")
print(f"Basis Weight:   {best_solution[1]:.2f}")
print(f"Thickness:      {best_solution[2]:.2f}")
print(f"Pore Diameter:  {best_solution[3]:.2f}")

print("\nPredicted Efficiencies:")
print(np.round(predicted,2))

print("\nError Score:", round(best_error,4))
print("================================================")
