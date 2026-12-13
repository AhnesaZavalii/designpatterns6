
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from src.data.loader import load_data
from src.data.split import split_data

if __name__ == "__main__":
    train, val, _ = split_data(load_data())
    columns = ["OverallQual", "GrLivArea", "YearBuilt"]
    median = train[columns].median()
    model = LinearRegression()
    model.fit(train[columns].fillna(median), train.SalePrice)
    prediction = model.predict(val[columns].fillna(median))
    print("Validation MAE:", mean_absolute_error(val.SalePrice, prediction))
