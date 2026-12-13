from sklearn.preprocessing import StandardScaler, MinMaxScaler, FunctionTransformer


# Pattern: Strategy. Кожен засіб підтримує fit та transform.
class Standard(StandardScaler):
    pass


class MinMax(MinMaxScaler):
    pass


class NoScaling(FunctionTransformer):
    """Без функції FunctionTransformer повертає вхідні дані без змін."""
