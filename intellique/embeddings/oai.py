import openai
from typing import List, Dict, Any
from base import Embedder

class OpenAIEmbedding(Embedder):
    
    def __init__(self, api_key: str, model: str = "text-embedding-ada-002"):
        openai.api_key = api_key
        self.model = model

    def embed(self, text: str) -> List[float]:
        
        if isinstance(text, str):
            text = [text.replace("\n", " ")]
            
        response = openai.embeddings.create(
            input=text,
            model=self.model
        )
        # Extract embedding from response
        embedding = response['data'][0]['embedding']
        return embedding
