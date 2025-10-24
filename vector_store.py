from typing import List, Tuple, Optional
import numpy as np
import pickle
from pathlib import Path


class VectorStore:
    def __init__(self, storage_path: str = "vector_store.pkl"):
        self.storage_path = storage_path
        self.documents: List[str] = []
        self.embeddings: List[np.ndarray] = []
        self.metadata: List[dict] = []
    
    def add_documents(self, documents: List[str], embeddings: List[np.ndarray], metadata: Optional[List[dict]] = None) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")
        
        self.documents.extend(documents)
        self.embeddings.extend(embeddings)
        
        if metadata is None:
            metadata = [{} for _ in documents]
        self.metadata.extend(metadata)
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5, threshold: float = 0.0) -> List[Tuple[str, float, dict]]:
        if not self.embeddings:
            return []
        
        similarities = [self._cosine_similarity(query_embedding, emb) for emb in self.embeddings]
        
        filtered_indices = [i for i, sim in enumerate(similarities) if sim >= threshold]
        
        if not filtered_indices:
            return []
        
        filtered_similarities = [similarities[i] for i in filtered_indices]
        sorted_indices = np.argsort(filtered_similarities)[::-1][:top_k]
        
        results = [
            (self.documents[filtered_indices[i]], filtered_similarities[i], self.metadata[filtered_indices[i]])
            for i in sorted_indices
        ]
        
        return results
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        return float(np.dot(vec1, vec2))
    
    def save(self) -> None:
        data = {
            'documents': self.documents,
            'embeddings': self.embeddings,
            'metadata': self.metadata
        }
        with open(self.storage_path, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self) -> bool:
        if not Path(self.storage_path).exists():
            return False
        
        with open(self.storage_path, 'rb') as f:
            data = pickle.load(f)
        
        self.documents = data['documents']
        self.embeddings = data['embeddings']
        self.metadata = data['metadata']
        return True
    
    def clear(self) -> None:
        self.documents = []
        self.embeddings = []
        self.metadata = []
    
    def get_stats(self) -> dict:
        return {
            'num_documents': len(self.documents),
            'embedding_dim': len(self.embeddings[0]) if self.embeddings else 0,
            'storage_path': self.storage_path
        }
