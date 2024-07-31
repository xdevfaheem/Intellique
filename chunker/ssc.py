import torch
import spacy
import numpy as np
from sentence_transformers import SimilarityFunction
from base import Chunker

class SpacySemanticChunker(Chunker):

    def __init__(self, embedder, similarity_threshold=0.80):

        self.embedder = embedder
        self.similarity_threshold = float(similarity_threshold)
        self.spacy_nlp = spacy.load('en_core_web_sm')
        self.similarity_fn = embedder.get_similarity

    def _split_sentences(self, text):
        # Use regular expressions to split the text into sentences based on punctuation followed by whitespace.
        # sentences = re.split(r'(?<=[.?!])\s+', text) # self.spacy_nlp(text).sents
        sentences = self.spacy_nlp(text).sents
        return [str(sent.text).strip() for sent in sentences]

    def _calculate_cosine_distances(self, embeddings):
        # Calculate the cosine distance (1 - cosine similarity) between consecutive embeddings.
        distances = []
        for i in range(1, len(embeddings)):
            similarity = self.similarity_fn([embeddings[i]], [embeddings[i - 1]])
            # distance = 1 - similarity
            distances.append(similarity)
        return distances


    def chunk(self, file_path, group_max_sentences=5):

        # extract text from file and create sentences split
        text = self._extract_text(file_path)
        sentences = self._split_sentences(text)
        if len(sentences) == 0:
            return []
        # generate embeddings and calculate cosine distances
        embeddings = self.embedder(sentences, batch_size=8, progress_bar=True, return_type="list")
        distances = self._calculate_cosine_distances(embeddings)

        # The first sentence is always in the first group.
        groups = [[sentences[0]]]
        for i in range(1, len(sentences)):

            if len(groups[-1]) >= group_max_sentences:
                groups.append([sentences[i]])

            elif distances[i - 1] >= self.similarity_threshold:
                groups[-1].append(sentences[i])

            else:
                groups.append([sentences[i]])

        return [" ".join(g) for g in groups]
