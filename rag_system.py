from typing import List, Tuple, Optional, Dict
from embeddings import EmbeddingService
from vector_store import VectorStore
from chat import ChatService


class RAGSystem:
    def __init__(
        self,
        embedding_model: str = "gemini-embedding-001",
        chat_model: str = "gpt-4o-mini",
        storage_path: str = "vector_store.pkl",
        embedding_dim: int = 768
    ):
        self.embedding_service = EmbeddingService(model=embedding_model, output_dim=embedding_dim)
        self.vector_store = VectorStore(storage_path=storage_path)
        self.chat_service = ChatService(model=chat_model)
    
    def index_documents(self, documents: List[str], metadata: Optional[List[dict]] = None) -> None:
        embeddings = self.embedding_service.embed_texts(documents)
        self.vector_store.add_documents(documents, embeddings, metadata)
    
    def search(self, query: str, top_k: int = 5, threshold: float = 0.0) -> List[Tuple[str, float, dict]]:
        query_embedding = self.embedding_service.embed_query(query)
        return self.vector_store.search(query_embedding, top_k, threshold)
    
    def query(self, question: str, top_k: int = 3, threshold: float = 0.0, chat_history: Optional[List[Dict[str, str]]] = None) -> Tuple[str, List[Tuple[str, float, dict]]]:
        results = self.search(question, top_k, threshold)
        
        context_documents = [doc for doc, score, meta in results]
        
        answer = self.chat_service.chat_with_context(question, context_documents, chat_history)
        
        return answer, results
    
    def save(self) -> None:
        self.vector_store.save()
    
    def load(self) -> bool:
        return self.vector_store.load()
    
    def clear(self) -> None:
        self.vector_store.clear()
    
    def get_stats(self) -> dict:
        return self.vector_store.get_stats()
