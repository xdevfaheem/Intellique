from abc import ABC, abstractmethod
import pymupdf
import docx

class Chunker(ABC):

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

    @abstractmethod
    def chunk(self, text):
        raise NotImplementedError
