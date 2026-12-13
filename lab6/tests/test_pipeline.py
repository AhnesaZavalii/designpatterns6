import numpy as np
from src.data.loader import load_data, FEATURES
from src.data.split import split_data
from src.preprocessing.preprocess import PrepareData
from src.models.factory import make_scaler


def test_split():
    train, val, test = split_data(load_data())
    assert [len(train), len(val), len(test)] == [1022, 219, 219]
    assert len(set(train.index) | set(val.index) | set(test.index)) == 1460


def test_fill_and_derive():
    train, val, _ = split_data(load_data())
    prep = PrepareData().fit(train[FEATURES])
    row = val[FEATURES].head(1).copy()
    row[["TotalBsmtSF", "GarageCars", "GrLivArea"]] = np.nan
    row["Neighborhood"] = "Blueste"
    row["CentralAir"] = None
    result = prep.transform(row).iloc[0]
    assert result.TotalSF == result.FirstFlrSF
    assert result.HouseAge == result.YrSold - result.YearBuilt
    assert result.GarageCars == 0 and result.Neighborhood == "Other"
    assert result.GrLivArea == train.GrLivArea.median()
    assert result.CentralAir == train.CentralAir.mode()[0]


def test_extension():
    scaler = make_scaler("src.scaling.robust.Robust")
    assert scaler.fit_transform([[1], [2], [9]])[1, 0] == 0
