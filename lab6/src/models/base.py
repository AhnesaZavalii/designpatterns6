from abc import ABC, abstractmethod


# Pattern: Strategy. Кожен клас повертає регресор з методами fit та predict.
class ModelStrategy(ABC):
    @abstractmethod
    def build(self):
        pass
