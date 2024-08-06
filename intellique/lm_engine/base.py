from abc import ABC, abstractmethod
from typing import Generator, Dict, List

class LM(ABC):

    @abstractmethod
    def chat(self, messages: List[Dict[str, str]]) -> str:
        pass

    @abstractmethod
    def stream_chat(self, messages: List[Dict[str, str]]) -> Generator[str]:
        pass
