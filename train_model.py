# ============================================================
# train_model.py  —  Smart Home Value Estimator
# ------------------------------------------------------------
# Builds a Linear Regression model that estimates the market
# value of a house from its basic details.
#
# Workflow followed here:
#   (a) read the data file
#   (b) take a quick look at the data
#   (c) deal with any empty cells
#   (d) decide the inputs (X) and the output (y)
#   (e) keep some data aside for testing
#   (f) fit the Linear Regression model
#   (g) check how good the model is (MAE / MSE / R2)
#   (h) store the model on disk with Joblib
#
# Run once in the terminal:   python train_model.py
# ============================================================

import pandas as pd                                   # table handling
import joblib                                         # model save/load
from sklearn.linear_model import LinearRegression     # our algorithm
from sklearn.model_selection import train_test_split  # train/test splitting
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---- (a) Read the data file --------------------------------
print("(a) Reading house_price.csv ...")
houses = pd.read_csv("house_price.csv")

# ---- (b) Quick look at the data ----------------------------
print("\n(b) Quick look:")
print("Rows and columns :", houses.shape)
print(houses.head())

# ---- (c) Deal with empty cells (if any exist) --------------
print("\n(c) Empty cells per column:")
print(houses.isnull().sum())
# Fill any empty numeric cell with that column's average value.
houses = houses.fillna(houses.mean(numeric_only=True))

# ---- (d) Inputs (X) and output (y) -------------------------
INPUT_COLS = ["area", "bedrooms", "bathrooms", "age", "location_score"]
OUTPUT_COL = "price"

X = houses[INPUT_COLS]   # what the model looks at
y = houses[OUTPUT_COL]   # what the model must guess

# ---- (e) Keep 25% of the rows aside for testing ------------
# random_state=7 makes the split identical on every run.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=7
)
print(f"\n(e) Training rows: {len(X_train)}   Testing rows: {len(X_test)}")

# ---- (f) Fit the Linear Regression model -------------------
print("\n(f) Fitting Linear Regression ...")
reg = LinearRegression()
reg.fit(X_train, y_train)

# ---- (g) Check the model on unseen (test) data -------------
guesses = reg.predict(X_test)

print("\n(g) Model report card:")
print(f"    MAE : {mean_absolute_error(y_test, guesses):.2f}")
print(f"    MSE : {mean_squared_error(y_test, guesses):.2f}")
print(f"    R2  : {r2_score(y_test, guesses):.4f}")

# ---- (h) Store the model on disk ---------------------------
joblib.dump(reg, "model.pkl")
print("\n(h) Saved model.pkl — now launch the app:  streamlit run app.py")
