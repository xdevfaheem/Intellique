from abc import ABC, abstractmethod
from typing import List, Dict, Any, Field
import pymupdf
import docx
from pydantic import BaseModel
from intellique.utils import install_package

class Chunk(BaseModel):
    text: str
    meta: dict = Field(default_factory=dict)

class Chunker(ABC):

    def __init__(self, ):
        
        try:
            import spacy
        except ImportError:
            print("spacy library is not installed. installing it now")
            install_package("spacy")
        
        model_name = "en_core_web_sm"
        if model_name not in spacy.util.get_installed_models():
            spacy.cli.download(model_name)
        self.sentencizer = spacy.load(model_name, exclude=["ner", "tagger"])

    def _extract_text(self, file_path: str):
        text = ""

        if file_path.endswith(".pdf"):
            pdf = pymupdf.open(file_path)
            for page in pdf:
                text += page.get_text()

        elif file_path.endswith(".docx"):
            doc = docx.Document(file_path)
            full_text = []
            for para in doc.paragraphs:
                text += para.text # + "\n"
        return text.strip()
    
    def split_sentences(self, text):
        # can also use regular expressions to split the text into sentences based on punctuation followed by whitespace.
        nlp = self.sentencizer(text)
        sentences = [sent for sent in nlp.sents]
        return [s.text.strip() for s in sentences]

    @abstractmethod
    def chunk(self, text):
        raise NotImplementedError
