from sklearn.model_selection import train_test_split
from src.config import CONFIG


def split_data(df):
    seed = CONFIG["random_state"]
    train, rest = train_test_split(df, test_size=0.30, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed)
    return train, val, test
