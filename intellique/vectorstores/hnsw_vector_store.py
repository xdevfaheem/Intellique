from tqdm.auto import tqdm
import shelve
import os
import glob
import hnswlib
import dbm
import numpy as np
import pickle
from configparser import ConfigParser

from tqdm.auto import tqdm
import shelve
import os
import glob
import hnswlib
import dbm
import numpy as np
import pickle

class VectorDB:
    def __init__(self, embedder, persist=False, persist_path="./", index=None, M=16, efc=100, efs=100, metric='cosine'):
        """
        A In-memory/Persistent vector store using the Hierarchical Navigable Small World (HNSW) algorithm.
        """
        self.embedder = embedder
        self.vector_dim = embedder.pooling_out_dim if not embedder.truncate_dim else int(embedder.pooling_out_dim - embedder.truncate_dim)
        self.persist = persist
        self.persist_path = persist_path

        if (persist and not os.path.exists(persist_path)):
            os.makedirs(self.persist_path, exist_ok=True) 
        
        self.index = index
        if not index:
            self.index = hnswlib.Index(space=metric, dim=self.vector_dim)
            self.index.init_index(max_elements=10000, ef_construction=efc, M=M)
            self.index.set_ef(efs)
        self.documents = {}

    def upload(self, chunks, ids=None, metadatas=None):
        try:
            ids = [str(i) for i in range(1, len(chunks) + 1)] if ids is None else ids
            metadatas = [None] * len(chunks) if metadatas is None else metadatas
            embeddings = self.embedder(chunks, batch_size=32, progress_bar=True, return_type="numpy")

            # Offload documents
            for chunk, id, metadata in zip(chunks, ids, metadatas):
                doc = {id: {"chunk": chunk, "metadata": metadata}}
                self.documents.update(doc)
            # Add embedding vector to index
            self.index.add_items(embeddings, ids)

            if self.persist:

                # Save documents
                with dbm.open(os.path.join(self.persist_path, "docs"), flag="c") as db:
                    for key, value in self.documents.items():
                        db[key] = pickle.dumps(value)
                # Save index
                with shelve.open(os.path.join(self.persist_path, "index"), flag="c") as db:
                    db["index"] = self.index

        except Exception as e:
            print("Error Encountered!!! \n\n{}".format(e))
            raise e

    def retrieve(self, query, top_k=3, prompt=None):  # TODO: add filter argument
        retrieved_output = []
        query_embedding = self.embedder(query, batch_size=4, progress_bar=False, return_type="numpy", prompt=prompt)
        ids, distances = self.index.knn_query(query_embedding, k=top_k)

        # Prepare output
        for id, distance in zip(ids[0], distances[0]):
            attribute = self.documents.get(str(id))
            chunk = attribute["chunk"]
            metadata = attribute["metadata"]
            doc = {"id": id, "distance": distance, "chunk": chunk, "metadata": metadata}
            retrieved_output.append(doc)
        return retrieved_output

    @classmethod
    def load_vdb(cls, path, embedder):
        doc_path = os.path.join(path, "docs")
        index_path = os.path.join(path, "index")
        if os.path.exists(doc_path + ".db") and os.path.exists(index_path + ".db"):
            # Load index
            with shelve.open(index_path, flag="r") as db:
                index = db["index"]
            # Load class and class documents attribute
            cls_obj = cls(embedder, persist_path=path, index=index)
            with dbm.open(doc_path, flag="r") as db:
                cls_obj.documents = {k.decode(): pickle.loads(v) for k, v in dict(db).items()}
            return cls_obj
        else:
            raise FileNotFoundError(f"Either {doc_path}.db file or {index_path}.db file doesn't exist. Make sure you set `persist=True` and uploaded documents correctly!")

    def delete(self):
        if os.path.exists(self.persist_path):
            # Delete index and documents
            os.remove(os.path.join(self.persist_path, 'docs.db'))
            for file in glob.glob(os.path.join(self.persist_path, "index*")):
                os.remove(file)
            print("Vector store deleted successfully", end="\n\n")
        else:
            print("Vector store does not exist", end="\n\n")
