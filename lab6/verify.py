import numpy as np
from src.config import CONFIG
from src.data.loader import load_data, FEATURES
from src.data.split import split_data
from src.repository.local import LocalModelRepository


if __name__ == "__main__":
    _, val, _ = split_data(load_data())
    pipe, _, meta = LocalModelRepository().load(CONFIG["version"])
    values = pipe.predict(val[FEATURES].head())
    np.testing.assert_allclose(values, meta["check_predictions"], rtol=1e-10)
    print("Reload check: 5/5 OK")
