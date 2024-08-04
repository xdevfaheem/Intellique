from abc import ABC, abstractmethod
from typing import Generator

class LM(ABC):

    @abstractmethod
    def completion(self, prompt) -> str:
        pass

    @abstractmethod
    def stream_completion(self, prompt) -> Generator[str]:
        pass
