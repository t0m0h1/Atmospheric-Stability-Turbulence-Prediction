import numpy as np
import pickle
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

np.random.seed(42)
n = 8000

heights = np.random.uniform(1, 150, n)
wind = np.random.uniform(1, 15, n)
roughness = np.random.choice([0.1, 0.5, 0.9], n)
stability = np.random.uniform(-2, 2, n)

X = np.column_stack([heights, wind, roughness, stability])

turbulence = (
    0.6 * roughness * np.exp(-heights / 40)
    + 0.3 * abs(stability)
    + 0.1 * (wind / 15)
)
turbulence += np.random.normal(0, 0.05, n)
turbulence = np.clip(turbulence, 0, 1)

source = []
for z, r, s in zip(heights, roughness, stability):
    if z < 30 and r > 0.7:
        source.append("buildings")
    elif z < 40 and r > 0.3:
        source.append("trees")
    elif abs(s) > 1:
        source.append("thermal")
    else:
        source.append("clean_air")

turb_model = RandomForestRegressor(n_estimators=200, random_state=42)
src_model = RandomForestClassifier(n_estimators=200, random_state=42)

turb_model.fit(X, turbulence)
src_model.fit(X, source)

with open("turbulence_model.pkl", "wb") as f:
    pickle.dump(turb_model, f)

with open("source_model.pkl", "wb") as f:
    pickle.dump(src_model, f)

print("Models trained and saved.")
