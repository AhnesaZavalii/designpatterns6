from sklearn.ensemble import RandomForestRegressor
from src.models.base import ModelStrategy
from src.config import CONFIG


class Forest8(ModelStrategy):
    def build(self):
        return RandomForestRegressor(n_estimators=200, random_state=CONFIG["random_state"], max_depth=8)
