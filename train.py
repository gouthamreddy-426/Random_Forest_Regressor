import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

# --------------------------------
# LOAD DATASET
# --------------------------------

df = pd.read_csv(
    "data/startup_valuation.csv"
)

# --------------------------------
# FEATURES & TARGET
# --------------------------------

X = df[
    [
        'funding_amount',
        'team_size',
        'monthly_users',
        'revenue',
        'years_market'
    ]
]

y = df['valuation']

# --------------------------------
# TRAIN TEST SPLIT
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------
# FEATURE SCALING
# --------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

# --------------------------------
# MODEL
# --------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=6,
    random_state=42
)

# --------------------------------
# TRAIN MODEL
# --------------------------------

model.fit(
    X_train_scaled,
    y_train
)

# --------------------------------
# SAVE MODEL
# --------------------------------

pickle.dump(
    model,
    open(
        "models/random_forest_regressor.pkl",
        "wb"
    )
)

pickle.dump(
    scaler,
    open(
        "models/scaler.pkl",
        "wb"
    )
)

print("Random Forest Regressor Saved!")