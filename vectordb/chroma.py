import chromadb
from chromadb.config import Settings
import chromadb.utils.embedding_functions as embedding_functions

class ChromaDB:

    def __init__(self, embedder, collection_name="test", prompt=None):
        client = chromadb.PersistentClient(path="./chroma/", settings=Settings(allow_reset=True))
        client.reset()
        self.embedder = embedder
        self.collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self.prompt = prompt

    def upload(self, chunks, metadatas=[], ids=[]):
        ids = [str(i) for i in range(1, len(chunks)+1)] if not ids else ids
        mds = [None for _ in range(1, len(chunks)+1)] if not metadatas else metadatas
        embeddings = self.embedder(chunks, batch_size=32, progress_bar=True, return_type="list")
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
            query_embeddings=self.embedder(query, prompt=self.prompt, return_type="list"),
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
