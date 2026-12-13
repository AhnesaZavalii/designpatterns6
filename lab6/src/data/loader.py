import pandas as pd
from sklearn.datasets import fetch_openml
from src.config import ROOT

NUM = ["OverallQual", "GrLivArea", "FirstFlrSF", "TotalBsmtSF",
       "GarageCars", "YearBuilt", "YrSold", "FullBath", "TotRmsAbvGrd"]
CAT = ["Neighborhood", "KitchenQual", "CentralAir"]
FEATURES = NUM + CAT


def load_data():
    path = ROOT / "data/train.csv"
    if not path.exists():
        df = fetch_openml(data_id=42165, as_frame=True).frame
        path.parent.mkdir(exist_ok=True)
        df.rename(columns={"1stFlrSF": "FirstFlrSF"})[FEATURES + ["SalePrice"]].to_csv(path, index=False)
    df = pd.read_csv(path).rename(columns={"1stFlrSF": "FirstFlrSF"})
    return df[FEATURES + ["SalePrice"]]
