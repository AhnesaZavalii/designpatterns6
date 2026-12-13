from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def evaluate(actual, prediction):
    return {
        "mae": mean_absolute_error(actual, prediction),
        "rmse": root_mean_squared_error(actual, prediction),
        "r2": r2_score(actual, prediction),
    }
