import pandas as pd


# Pattern: Facade. API не працює з таблицями чи моделлю напряму.
class PredictionService:
    def __init__(self, repository, version):
        self.pipeline, self.schema, self.meta = repository.load(version)
        self.version = version

    def predict_many(self, rows):
        frame = pd.DataFrame(rows)[self.schema["feature_order"]]
        return self.pipeline.predict(frame).tolist()

    def predict_one(self, payload):
        return self.predict_many([payload])[0]
