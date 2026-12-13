def add_features(frame):
    result = frame.copy()
    result["TotalSF"] = result["TotalBsmtSF"] + result["FirstFlrSF"]
    result["HouseAge"] = result["YrSold"] - result["YearBuilt"]
    return result
