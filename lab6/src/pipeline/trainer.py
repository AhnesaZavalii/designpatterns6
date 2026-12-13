import pandas as pd
from sklearn.pipeline import Pipeline
from src.config import CONFIG, ROOT
from src.data.loader import FEATURES
from src.preprocessing.preprocess import PrepareData, make_encoder
from src.features.selector import make_selector
from src.models.factory import make_model, make_scaler
from src.evaluation.metrics import evaluate


def build_pipeline(model, scaler, k, derived):
    return Pipeline([
        ("prepare", PrepareData(CONFIG["rare_threshold"], derived)),
        ("encode", make_encoder()),
        ("select", make_selector(k)),
        ("scale", make_scaler(scaler)),
        ("model", make_model(model)),
    ])


def compare(train, val):
    results = []
    best = None
    for name, scalers in CONFIG["models"].items():
        for scaler in scalers:
            for k in CONFIG["selection"]:
                for derived in CONFIG["derived"]:
                    pipe = build_pipeline(name, scaler, k, derived)
                    pipe.fit(train[FEATURES], train.SalePrice)
                    train_scores = evaluate(train.SalePrice, pipe.predict(train[FEATURES]))
                    val_scores = evaluate(val.SalePrice, pipe.predict(val[FEATURES]))
                    row = dict(model=name, scaler=scaler, k=k, derived=derived)
                    for metric in val_scores:
                        row["train_" + metric] = train_scores[metric]
                        row["val_" + metric] = val_scores[metric]
                    results.append(row)
                    # Без нових ознак запускаємо лише контрольне порівняння.
                    if derived and (best is None or val_scores["mae"] < best["metrics_val"]["mae"]):
                        best = dict(model=name, scaler=scaler, k=k, derived=derived,
                                    metrics_val=val_scores, metrics_train=train_scores)
                        winner = pipe

    table = pd.DataFrame(results)
    table.to_csv(ROOT / "docs/comparison.csv", index=False)
    print(table.round(4).to_string(index=False))
    return winner, best
