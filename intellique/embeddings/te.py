from typing import List
from text_embedder import TextEmbedder as TE
from .base import Embedder

class TextEmbedder(Embedder):
    
    def __init__(self, model_id, **kwargs):
        self.client = TE(model_id, **kwargs)

    def embed(self, text) -> List[float] | List[List]:
        return self.client.embed(text)