from abc import ABC, abstractmethod

class BaseLM(ABC):

    @abstractmethod
    def __call__(self, messages) -> str:
        raise NotImplementedError
