from sklearn.dummy import DummyRegressor
from src.models.base import ModelStrategy



class Dummy(ModelStrategy):
    def build(self):
        return DummyRegressor(strategy="median")
