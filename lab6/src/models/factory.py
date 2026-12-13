from importlib import import_module
from src.models.dummy import Dummy
from src.models.ridge import LinearRidge
from src.models.forest import Forest
from src.models.forest8 import Forest8
from src.scaling.scalers import Standard, MinMax, NoScaling

MODELS = {"dummy": Dummy, "ridge": LinearRidge, "forest": Forest, "forest8": Forest8}
SCALERS = {"none": NoScaling, "standard": Standard, "minmax": MinMax}


# Pattern: Factory. Для власного класу в YAML можна вказати модуль.Клас.
def find_class(name, registry):
    if name in registry:
        return registry[name]
    module, class_name = name.rsplit(".", 1)
    return getattr(import_module(module), class_name)


def make_model(name):
    return find_class(name, MODELS)().build()


def make_scaler(name):
    return find_class(name, SCALERS)()
