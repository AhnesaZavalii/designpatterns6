from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from src.data.loader import NUM, CAT
from src.preprocessing.engineer import add_features


class PrepareData(TransformerMixin, BaseEstimator):
    def __init__(self, threshold=0.01, derived=True):
        self.threshold = threshold
        self.derived = derived

    def fit(self, X, y=None):
        # Зберігаємо статистику лише навчальної частини.
        self.fill_values_ = X[NUM].median().to_dict()
        self.fill_values_.update(TotalBsmtSF=0, GarageCars=0)
        self.fill_values_.update(X[CAT].mode().iloc[0].to_dict())
        counts = X["Neighborhood"].value_counts()
        self.rare_ = counts[counts < len(X) * self.threshold].index.tolist()
        return self

    def transform(self, X):
        result = X.fillna(self.fill_values_)
        result["Neighborhood"] = result["Neighborhood"].replace(self.rare_, "Other")
        if self.derived:
            return add_features(result)
        return result


def make_encoder():
    # Усі інші колонки вже числові.
    return ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)
    ], remainder="passthrough", verbose_feature_names_out=False)
