from typing import List
import numpy as np
from google import genai
from google.genai import types


class EmbeddingService:
    def __init__(self, model: str = "gemini-embedding-001", output_dim: int = 768):
        self.client = genai.Client()
        self.model = model
        self.output_dim = output_dim
    
    def embed_texts(self, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[np.ndarray]:
        if isinstance(texts, str):
            texts = [texts]
        
        result = self.client.models.embed_content(
            model=self.model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.output_dim
            )
        )
        
        embeddings = [np.array(e.values) for e in result.embeddings]
        
        normalized_embeddings = [self._normalize(emb) for emb in embeddings]
        
        return normalized_embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        result = self.client.models.embed_content(
            model=self.model,
            contents=query,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=self.output_dim
            )
        )
        
        embedding = np.array(result.embeddings[0].values)
        return self._normalize(embedding)
    
    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm
