from abc import ABC, abstractmethod
from typing import Generator, Dict, List

class LM(ABC):

    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        pass

    @abstractmethod
    def stream_chat(self, messages: List[Dict[str, str]], **kwargs) -> Generator[str]:
        pass
    
    @property
    def is_function_calling_supported():
        pass