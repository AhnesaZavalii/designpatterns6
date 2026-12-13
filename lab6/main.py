import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from src.api.schemas import HouseFeatures
from src.config import CONFIG, ROOT
from src.data.loader import load_data, FEATURES
from src.data.split import split_data
from src.pipeline.trainer import compare
from src.evaluation.metrics import evaluate
from src.evaluation.plots import save_plots
from src.repository.local import LocalModelRepository


def make_schema(pipe):
    fields = HouseFeatures.model_json_schema()["properties"]
    categories = pipe["encode"].named_transformers_["categories"].categories_
    return {
        "feature_order": FEATURES,
        "types": {key: fields[key]["type"] for key in FEATURES},
        "categorical_values": {
            "Neighborhood": categories[0].tolist(),
            "KitchenQual": fields["KitchenQual"]["enum"],
            "CentralAir": fields["CentralAir"]["enum"],
        },
        "rare_neighborhoods": pipe["prepare"].rare_,
        "derived_features": ["TotalSF", "HouseAge"] if pipe["prepare"].derived else [],
    }


def main():
    train, val, test = split_data(load_data())
    pipe, meta = compare(train, val)
    prediction = pipe.predict(test[FEATURES])
    meta["metrics_test"] = evaluate(test.SalePrice, prediction)
    save_plots(test.SalePrice, prediction)

    meta["version"] = CONFIG["version"]
    meta["date"] = datetime.now(timezone.utc).isoformat()
    meta["python"] = platform.python_version()
    meta["libraries"] = {lib: version(lib) for lib in ["numpy", "pandas", "scikit-learn", "joblib", "scipy"]}
    meta["selected_features"] = pipe["model"].n_features_in_
    meta["check_predictions"] = pipe.predict(val[FEATURES].head()).tolist()
    LocalModelRepository().save(pipe, make_schema(pipe), meta)
    print("Best model:", meta["model"], "Test:", meta["metrics_test"])
    subprocess.run([sys.executable, "verify.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
