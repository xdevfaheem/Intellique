from tqdm.auto import tqdm
import shelve
import os
import glob
import hnswlib
import dbm
import numpy as np
import pickle
from intellique.embeddings.base import Embedder

class HnswVectorStore:
    def __init__(self, embedder: Embedder, persist=False, persist_path="./", vector_dim=512, M=16, efc=100, efs=100, metric='cosine'):
        """
        A Hierarchical Navigable Small World index store using the Hierarchical Navigable Small World (HNSW) algorithm.
        """
        self.embedder = embedder
        self.persist = persist
        self.persist_path = persist_path

        self.index = hnswlib.Index(space=metric, dim=vector_dim)
        self.index.init_index(max_elements=10000, ef_construction=efc, M=M)
        self.index.set_ef(efs)
        self.documents = {}

        # create a dir if not already
        if persist:
            self.doc_path = os.path.join(persist_path, "docs")
            self.index_path = os.path.join(persist_path, "index")

            if not os.path.exists(persist_path):
                os.makedirs(self.persist_path, exist_ok=True)
                    
            else:
                with shelve.open(self.index_path, flag="r") as db:
                    self.index = db["index"]
                with dbm.open(self.doc_path, flag="r") as db:
                    self.documents = {k.decode(): pickle.loads(v) for k, v in dict(db).items()}
                

    def upload(self, chunks, ids=[], metadatas=[]):
        try:
            chunks = [chunks] if not isinstance(chunks, list) else chunks
            embeddings = self.embedder.embed(chunks)
            ids = [str(i) for i in range(1, len(chunks) + 1)] if not ids else ids
            metadatas = [{} for _ in len(chunks)] if not metadatas else metadatas

            # Offload documents
            for chunk, id, metadata in zip(chunks, ids, metadatas):
                doc = {id: {"chunk": chunk, "metadata": metadata}}
                self.documents.update(doc)

            # Add embedding vector to index
            self.index.add_items(embeddings, ids)

            if self.persist:

                # Save documents
                with dbm.open(self.doc_path, flag="c") as db:
                    for key, value in self.documents.items():
                        db[key] = pickle.dumps(value)
                # Save index
                with shelve.open(self.doc_path, flag="c") as db:
                    db["index"] = self.index

        except Exception as e:
            print("Error Encountered!!! \n\n{}".format(e))
            raise e

    def retrieve(self, query, top_k=3, prompt=None):  # TODO: add filter argument
        retrieved_output = []
        query_embedding = self.embedder.embed(query)
        ids, distances = self.index.knn_query(query_embedding, k=top_k)

        # Prepare output
        for id, distance in zip(ids[0], distances[0]):
            attribute = self.documents.get(str(id))
            chunk = attribute["chunk"]
            metadata = attribute["metadata"]
            doc = {"id": id, "distance": distance, "chunk": chunk, "metadata": metadata}
            retrieved_output.append(doc)
        return retrieved_output