from abc import ABC, abstractmethod
from typing import Generator

class LM(ABC):

    @abstractmethod
    def chat(self, messages) -> str:
        pass

    @abstractmethod
    def stream_chat(self, messages) -> Generator[str]:
        pass
