from sklearn.linear_model import Ridge
from src.models.base import ModelStrategy



class LinearRidge(ModelStrategy):
    def build(self):
        return Ridge(alpha=10.0)
