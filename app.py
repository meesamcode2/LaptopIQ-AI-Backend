import pandas as pd
import numpy as np
from pathlib import Path

raw = pd.read_csv(Path(__file__).with_name("laptopData.csv"))

df = raw.drop(columns=["Unnamed: 0"])

df = df.dropna(how="all")

df = df.drop_duplicates()

# Replace invalid values
df = df.replace("?", np.nan)

# Remove units
df["Weight"] = df["Weight"].str.replace("kg", "")
df["Ram"] = df["Ram"].str.replace("GB", "")

# Convert into numeric values
df["Inches"] = pd.to_numeric(df["Inches"], errors="coerce")
df["Weight"] = pd.to_numeric(df["Weight"], errors="coerce")
df["Ram"] = pd.to_numeric(df["Ram"], errors="coerce")

# Remove missing values
df = df.dropna()
before_filter = len(df)

# Filter unusual values
df = df[df["Inches"].between(10, 19)]
df = df[df["Weight"].between(0.5, 6)]

def get_storage(memory, storage_type):
    total = 0

    for drive in memory.split("+"):
        if storage_type in drive:
            size = drive.strip().split()[0]

            if "TB" in size:
                size = float(size.replace("TB", "")) * 1000
            else:
                size = float(size.replace("GB", ""))

            total = total + size

    return int(total)

df["SSD"] = df["Memory"].apply(get_storage, args=("SSD",))
df["HDD"] = df["Memory"].apply(get_storage, args=("HDD",))
df["Flash"] = df["Memory"].apply(get_storage, args=("Flash",))
df["Hybrid"] = df["Memory"].apply(get_storage, args=("Hybrid",))

cpu_words = df["Cpu"].str.split()
df["CPU"] = cpu_words.str[:3].str.join(" ").str.lower()

speed = cpu_words.str[-1].str.replace("GHz", "")
df["GHz"] = speed.astype(float)
df["GPU"] = df["Gpu"].str.split().str[0]

screen = df["ScreenResolution"]
resolution = screen.str.split().str[-1]
df["Width"] = resolution.str.split("x").str[0].astype(int)
df["Touch"] = screen.str.contains("Touchscreen").astype(int)

numbers = ["Ram", "Inches", "Weight", "GHz", "SSD", "HDD",
           "Flash", "Hybrid", "Width", "Touch"]
categories = ["Company", "TypeName", "CPU", "GPU", "OpSys"]
features = numbers + categories

X = df[features]
y = df["Price"]

from sklearn.model_selection import GroupShuffleSplit

groups = X.groupby(features).ngroup()
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

# The splitter returns positions of training and test rows.
train_rows, test_rows = next(splitter.split(X, y, groups))

X_train = X.iloc[train_rows]
X_test = X.iloc[test_rows]
y_train = y.iloc[train_rows]
y_test = y.iloc[test_rows]

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

scaler = StandardScaler()
encoder = OneHotEncoder(handle_unknown="ignore")

prep = ColumnTransformer([
    ("scale", scaler, numbers),
    ("encode", encoder, categories)
])

train = prep.fit_transform(X_train)
test = prep.transform(X_test)

from sklearn.neighbors import KNeighborsRegressor

k = 5
knn = KNeighborsRegressor(n_neighbors=k)
knn.fit(train, y_train)
knn_pred = knn.predict(test)

from sklearn.tree import DecisionTreeRegressor

tree = DecisionTreeRegressor(max_depth=8, min_samples_leaf=4, random_state=42)
tree.fit(train, y_train)
tree_pred = tree.predict(test)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def scores(prediction):
    mae = mean_absolute_error(y_test, prediction)
    rmse = np.sqrt(mean_squared_error(y_test, prediction))
    r2 = r2_score(y_test, prediction)
    return [mae, rmse, r2]

baseline = np.full(len(y_test), y_train.median())
results = pd.DataFrame(columns=["MAE", "RMSE", "R2"])
results.loc["Training median"] = scores(baseline)
results.loc["KNN"] = scores(knn_pred)
results.loc["Decision tree"] = scores(tree_pred)

from sklearn.ensemble import RandomForestRegressor

forest = RandomForestRegressor(n_estimators=150, random_state=42)
forest.fit(train, y_train)
results.loc["Random forest"] = scores(forest.predict(test))

def performance():
    """Return test-set metrics in dataset units and R²."""
    return dict(rows=len(df), training=len(train_rows), testing=len(test_rows),
                metrics=results.round(3).to_dict("index"))

def find_laptops(brand: str = "", minimum_ram: int = 0, budget: float | None = None):
    """Find up to 10 cheapest matching test examples. Budget uses original dataset units, never PKR."""
    matches = X_test.Company.str.contains(brand.strip(), case=False, regex=False) & (X_test.Ram >= minimum_ram)
    prices = y_test[matches].sort_values()
    if budget is not None:
        prices = prices[prices <= budget]
    return [dict(id=int(i), listed=float(p), specs=X.loc[i].to_dict()) for i,p in prices.head(10).items()]

def predict_price(laptop_id: int, ram: int | None = None, ssd: int | None = None):
    """Estimate a test laptop's price with optional RAM and SSD changes in GB. Use IDs from find_laptops. All prices are historical dataset units, not PKR or upgrade costs."""
    if laptop_id not in X_test.index:
        raise ValueError("Choose a valid ID from find_laptops.")
    sample = X_test.loc[[laptop_id]].copy()
    for key, value in [('Ram',ram),('SSD',ssd)]:
        if value is not None:
            if value != sample[key].iloc[0] and value not in X_train[key].unique():
                raise ValueError(f"Unknown {key} size. Use {sorted(map(int,X_train[key].unique()))}")
            sample[key] = value
    if sample[['SSD','Flash','HDD','Hybrid']].sum(axis=1).iloc[0] <= 0:
        raise ValueError("Choose at least one storage drive.")
    pair = prep.transform(pd.concat([X_test.loc[[laptop_id]], sample]))
    original, estimate = forest.predict(pair)
    return dict(original=round(original,2), estimate=round(estimate,2),
                change=round(estimate-original,2), listed=float(y_test.loc[laptop_id]),
                specs=sample.iloc[0].to_dict(), units="dataset units")

import os, secrets
from fastapi import FastAPI, Header, Depends, HTTPException
API_KEY = os.environ.get("LAPTOPIQ_KEY") or secrets.token_urlsafe(32)
def authorize(x_api_key: str = Header(default="")):
    if not secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(401,"Invalid API key")
app = FastAPI(title="LaptopIQ AI", dependencies=[Depends(authorize)],
              docs_url=None, redoc_url=None, openapi_url=None)
app.get("/metrics")(performance)
app.get("/search")(find_laptops)

@app.get("/predict")
def estimate(laptop_id:int, ram:int | None=None, ssd:int | None=None):
    try:
        return predict_price(laptop_id,ram,ssd)
    except ValueError as error:
        raise HTTPException(422,str(error))
if __name__ == "__main__":
    import uvicorn
    print("Private X-API-Key",API_KEY)
    uvicorn.run(app, host="127.0.0.1",port=8000)
