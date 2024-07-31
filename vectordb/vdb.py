from tqdm.auto import tqdm
import shelve
import os
import glob
import hnswlib
import dbm
import numpy as np
import pickle
from configparser import ConfigParser

class VDB:
    def __init__(self, embedder, persist=None, persist_path="./", index=None, M=16, efc=100, efs=100, metric='cosine'):

        self.embedder = embedder
        self.vector_dim = embedder.pooling_out_dim if not embedder.truncate_dim else int(embedder.pooling_out_dim - embedder.truncate_dim)
        self.persist = persist
        self.persist_path = persist_path
        self.index = index
        if not index:
            self.index = hnswlib.Index(metric, dim=self.vector_dim)
            self.index.init_index(max_elements=10000, ef_construction=efc, M=M)
            self.index.set_ef(efs)
        self.documents = {}

    def upload(self, chunks, ids=[], metadatas=[]):
        try:
            ids = [str(i) for i in range(1, len(chunks)+1)] if not ids else ids
            mds = [None]*len(chunks) if not metadatas else metadatas
            embeddings = self.embedder(chunks, batch_size=32, progress_bar=True, return_type="numpy")

            # offload documents
            for chunk, id, md in zip(chunks, ids, mds):
                doc = {id: {"chunk": chunk, "metadata": md}}
                self.documents.update(doc)
            # add embedding vector to index
            self.index.add_items(embeddings, ids)

            if self.persist:
                os.makedirs(self.persist_path, exist_ok=True)

                # save documents
                with dbm.open(os.path.join(self.persist_path, "docs"), flag="c") as db:
                    for key, value in self.documents.items():
                        db[key]= pickle.dumps(value)
                # save index
                with shelve.open(os.path.join(self.persist_path, "index"), flag="c") as db:
                    db["index"] = self.index

        except Exception as e:
            print("Error Encountered!!! \n\n{}".format(e.with_traceback))
            raise e

    def retrieve(self, query, top_k=3, prompt=None): # to-do: add filter arument
        retrieved_output = []
        query = self.embedder(query, batch_size=4, progress_bar=False, return_type="numpy", prompt=prompt)
        ids, distances = self.index.knn_query(query, k=top_k)

        # prepare output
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
        if (os.path.exists(doc_path+".db") & os.path.exists(index_path+".db")):
            # load index
            with shelve.open(index_path, flag="r") as db:
                index = db["index"]
            # load class and load class documents attribute
            cls_obj = cls(embedder, persist_path=path, index=index)
            with dbm.open(doc_path, flag="r") as db:
                cls_obj.documents = {k.decode(): pickle.loads(v) for k, v in dict(db).items()}
            return cls_obj
        else:
            raise FileNotFoundError("Either {} file or {} file doesn't exist. make sure you set `persist=True` and uploaded documents correctly!".format(doc_path, index_path))

    def delete(self):
        if os.path.exists(self.persist_path):
            # Delete index and documents
            os.remove(os.path.join(self.persist_path, 'docs.db'))
            for file in glob.glob(os.path.join(self.persist_path, "index*")):
                os.remove(file)
            print("Vector store deleted successfully", end="\n\n")
        else:
            print("Vector store does not exist", end="\n\n")
