from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from langchain_core.documents import Document
from typing import List

class MilvusIndexConstructionModule:
    def __init__(self,
                 model_name: str = "BAAI/bge-small-zh-v1.5",
                 milvus_host: str = "192.168.200.146",
                 milvus_port: str = "19530",
                 milvus_uri ="http://192.168.200.146:19530",
                 collection_name: str = "cook1"):
        self.model_name = model_name
        self.milvus_host = milvus_host
        self.milvus_port = milvus_port
        self.milvus_uri = milvus_uri
        self.collection_name = collection_name
        self.embeddings = None
        self.vectorstore = None
        self.setup_embeddings()

    def setup_embeddings(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

    def build_vector_index(self, chunks: List[Document]) -> Milvus:
        if not chunks:
            raise ValueError("文档块列表不能为空")
        self.vectorstore = Milvus.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            # connection_args={"host": self.milvus_host, "port": self.milvus_port},
            connection_args={"uri": self.milvus_uri},
            collection_name=self.collection_name
        )
        return self.vectorstore

    def add_documents(self, new_chunks: List[Document]):
        if not self.vectorstore:
            # 如果没有已连接索引，重新连接
            self.vectorstore = Milvus(
                embedding_function=self.embeddings,
                connection_args={"uri": self.milvus_uri},
                collection_name=self.collection_name
            )
        self.vectorstore.add_documents(new_chunks)

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        if not self.vectorstore:
            self.vectorstore = Milvus(
                embedding_function=self.embeddings,
                connection_args={"uri": self.milvus_uri},
                collection_name=self.collection_name
            )
        return self.vectorstore.similarity_search(query, k=k)

    def load_index(self) -> Milvus:
        """
        加载已有 Milvus collection，如果 collection 不存在则返回 None
        """
        try:
            # 尝试连接现有 collection
            self.vectorstore = Milvus(
                embedding_function=self.embeddings,
                connection_args={"uri": self.milvus_uri},
                collection_name=self.collection_name
            )
            # 检查 collection 是否存在
            if self.vectorstore.client.has_collection(self.collection_name):
                return self.vectorstore
            else:
                return None
        except Exception as e:
            return None

if __name__ == '__main__':
    import os
    from data_preparation import DataPreparationModule
    # 如果你需要通过代理端⼝访问，还需要做如下配置
    os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
    os.environ["HTTP_PROXY"] = 'http://127.0.0.1:7890'

    path = r"D:\Users\34920\Desktop\deep learning\datawhalechina\cook-rag\dishes\breakfast\温泉蛋"
    process = DataPreparationModule(data_path=path)
    documents = process.load_documents()
    chunks = process.chunk_documents()

    index = MilvusIndexConstructionModule()

    index.build_vector_index(chunks)
    # index.save_index()
    print(index.similarity_search("如何做温泉蛋？", k=5))