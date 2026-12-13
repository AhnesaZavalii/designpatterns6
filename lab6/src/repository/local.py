import json
import joblib
from src.config import ROOT


# Pattern: Repository
class LocalModelRepository:
    def __init__(self, folder=ROOT / "artifacts"):
        self.folder = folder

    def save(self, pipeline, schema, metadata):
        path = self.folder / metadata["version"]
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, path / "model.joblib", compress=3)
        for name, data in [("feature_schema", schema), ("metadata", metadata)]:
            (path / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load(self, version):
        path = self.folder / version
        pipeline = joblib.load(path / "model.joblib")
        schema = json.loads((path / "feature_schema.json").read_text(encoding="utf-8"))
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        return pipeline, schema, metadata
