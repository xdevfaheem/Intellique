import chromadb
from chromadb.config import Settings
from intellique.embeddings.base import Embedder

class ChromaVectorStore:

    def __init__(self, embedder: Embedder, collection_name="test"):
        client = chromadb.PersistentClient(path="./chroma/", settings=Settings(allow_reset=True))
        self.embedder = embedder
        self.collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def upload(self, chunks, metadatas=[], ids=[]):
        chunks = [chunks] if not isinstance(chunks, list) else chunks

        embeddings = self.embedder.embed(chunks)
        ids = [str(i) for i in range(1, len(chunks)+1)] if not ids else ids
        mds = [None for _ in range(1, len(chunks)+1)] if not metadatas else metadatas
        for embedding, chunk, id, md in zip(embeddings, chunks, ids, mds):
            self.collection.upsert(
                embeddings=embedding,
                documents=chunk,
                metadatas=md,
                ids=id
            )

    def retrive(self, query, num_chunks=3, metadata_filter={}):

        retrived_outputs = []
        relevant_query = self.collection.query(
            query_embeddings=self.embedder.embed(query),
            n_results=num_chunks,
            where=metadata_filter,
        )

        for id, distance, md, doc in zip(relevant_query["ids"][0], relevant_query["distances"][0], relevant_query["metadatas"][0], relevant_query["documents"][0]):
            retrived_output = {}
            retrived_output["id"] = id
            retrived_output["distance"] = distance
            retrived_output["chunk"] = doc
            retrived_output["metadata"] = md
            retrived_outputs.append(retrived_output)
        return retrived_outputs
