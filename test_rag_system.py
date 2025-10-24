import pytest
import numpy as np
import tempfile
import os
from unittest.mock import Mock, patch, MagicMock
from typing import List

from embeddings import EmbeddingService
from vector_store import VectorStore
from chat import ChatService
from rag_system import RAGSystem


class TestVectorStore:
    def test_add_documents(self):
        store = VectorStore(storage_path="test_store.pkl")
        docs = ["doc1", "doc2"]
        embeddings = [np.array([1, 2, 3]), np.array([4, 5, 6])]
        
        store.add_documents(docs, embeddings)
        
        assert len(store.documents) == 2
        assert len(store.embeddings) == 2
        assert store.documents[0] == "doc1"
    
    def test_add_documents_with_metadata(self):
        store = VectorStore()
        docs = ["doc1"]
        embeddings = [np.array([1, 2, 3])]
        metadata = [{"category": "test"}]
        
        store.add_documents(docs, embeddings, metadata)
        
        assert store.metadata[0]["category"] == "test"
    
    def test_add_documents_mismatch_length(self):
        store = VectorStore()
        docs = ["doc1", "doc2"]
        embeddings = [np.array([1, 2, 3])]
        
        with pytest.raises(ValueError):
            store.add_documents(docs, embeddings)
    
    def test_cosine_similarity(self):
        store = VectorStore()
        vec1 = np.array([1, 0, 0])
        vec2 = np.array([1, 0, 0])
        
        similarity = store._cosine_similarity(vec1, vec2)
        
        assert similarity == pytest.approx(1.0)
    
    def test_search_empty_store(self):
        store = VectorStore()
        query_emb = np.array([1, 2, 3])
        
        results = store.search(query_emb, top_k=5)
        
        assert results == []
    
    def test_search_returns_top_k(self):
        store = VectorStore()
        docs = ["doc1", "doc2", "doc3"]
        embeddings = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.9, 0.1, 0.0]),
            np.array([0.0, 1.0, 0.0])
        ]
        
        store.add_documents(docs, embeddings)
        
        query_emb = np.array([1.0, 0.0, 0.0])
        results = store.search(query_emb, top_k=2)
        
        assert len(results) == 2
        assert results[0][0] == "doc1"
    
    def test_save_and_load(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp:
            store = VectorStore(storage_path=tmp.name)
            docs = ["doc1"]
            embeddings = [np.array([1, 2, 3])]
            
            store.add_documents(docs, embeddings)
            store.save()
            
            new_store = VectorStore(storage_path=tmp.name)
            loaded = new_store.load()
            
            assert loaded is True
            assert len(new_store.documents) == 1
            assert new_store.documents[0] == "doc1"
            assert np.array_equal(new_store.embeddings[0], np.array([1, 2, 3]))
            
            os.unlink(tmp.name)
    
    def test_load_nonexistent_file(self):
        store = VectorStore(storage_path="nonexistent.pkl")
        loaded = store.load()
        
        assert loaded is False
    
    def test_clear(self):
        store = VectorStore()
        docs = ["doc1"]
        embeddings = [np.array([1, 2, 3])]
        
        store.add_documents(docs, embeddings)
        store.clear()
        
        assert len(store.documents) == 0
        assert len(store.embeddings) == 0
        assert len(store.metadata) == 0
    
    def test_get_stats(self):
        store = VectorStore(storage_path="test.pkl")
        docs = ["doc1", "doc2"]
        embeddings = [np.array([1, 2, 3]), np.array([4, 5, 6])]
        
        store.add_documents(docs, embeddings)
        stats = store.get_stats()
        
        assert stats["num_documents"] == 2
        assert stats["embedding_dim"] == 3
        assert stats["storage_path"] == "test.pkl"
    
    def test_search_with_threshold(self):
        store = VectorStore()
        docs = ["doc1", "doc2", "doc3"]
        embeddings = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.9, 0.1, 0.0]),
            np.array([0.0, 1.0, 0.0])
        ]
        
        store.add_documents(docs, embeddings)
        
        query_emb = np.array([1.0, 0.0, 0.0])
        results = store.search(query_emb, top_k=5, threshold=0.85)
        
        assert len(results) == 2
        assert all(score >= 0.85 for _, score, _ in results)
    
    def test_search_threshold_filters_all(self):
        store = VectorStore()
        docs = ["doc1", "doc2"]
        embeddings = [
            np.array([0.1, 0.0, 0.0]),
            np.array([0.0, 0.1, 0.0])
        ]
        
        store.add_documents(docs, embeddings)
        
        query_emb = np.array([1.0, 0.0, 0.0])
        results = store.search(query_emb, top_k=5, threshold=0.9)
        
        assert len(results) == 0


class TestEmbeddingService:
    @patch('embeddings.genai.Client')
    def test_embed_texts_single_string(self, mock_client_class):
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        mock_embedding = Mock()
        mock_embedding.values = [0.1, 0.2, 0.3]
        mock_result = Mock()
        mock_result.embeddings = [mock_embedding]
        mock_client.models.embed_content.return_value = mock_result
        
        service = EmbeddingService()
        result = service.embed_texts("test text")
        
        assert len(result) == 1
        assert isinstance(result[0], np.ndarray)
    
    @patch('embeddings.genai.Client')
    def test_embed_texts_multiple(self, mock_client_class):
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        mock_embedding1 = Mock()
        mock_embedding1.values = [0.1, 0.2, 0.3]
        mock_embedding2 = Mock()
        mock_embedding2.values = [0.4, 0.5, 0.6]
        mock_result = Mock()
        mock_result.embeddings = [mock_embedding1, mock_embedding2]
        mock_client.models.embed_content.return_value = mock_result
        
        service = EmbeddingService()
        result = service.embed_texts(["text1", "text2"])
        
        assert len(result) == 2
    
    @patch('embeddings.genai.Client')
    def test_embed_query(self, mock_client_class):
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        mock_embedding = Mock()
        mock_embedding.values = [0.1, 0.2, 0.3]
        mock_result = Mock()
        mock_result.embeddings = [mock_embedding]
        mock_client.models.embed_content.return_value = mock_result
        
        service = EmbeddingService()
        result = service.embed_query("test query")
        
        assert isinstance(result, np.ndarray)
    
    @patch('embeddings.genai.Client')
    def test_normalize(self, mock_client_class):
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        service = EmbeddingService()
        vector = np.array([3.0, 4.0])
        
        normalized = service._normalize(vector)
        norm = np.linalg.norm(normalized)
        
        assert norm == pytest.approx(1.0)
    
    @patch('embeddings.genai.Client')
    def test_normalize_zero_vector(self, mock_client_class):
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        service = EmbeddingService()
        vector = np.array([0.0, 0.0])
        
        normalized = service._normalize(vector)
        
        assert np.array_equal(normalized, vector)


class TestChatService:
    @patch('chat.completion')
    def test_chat(self, mock_completion):
        mock_message = Mock()
        mock_message.content = "Test response"
        mock_choice = Mock()
        mock_choice.message = mock_message
        mock_response = Mock()
        mock_response.choices = [mock_choice]
        mock_completion.return_value = mock_response
        
        service = ChatService()
        messages = [{"role": "user", "content": "Hello"}]
        
        result = service.chat(messages)
        
        assert result == "Test response"
        mock_completion.assert_called_once()
    
    @patch('chat.completion')
    def test_chat_with_context(self, mock_completion):
        mock_message = Mock()
        mock_message.content = "Test response with context"
        mock_choice = Mock()
        mock_choice.message = mock_message
        mock_response = Mock()
        mock_response.choices = [mock_choice]
        mock_completion.return_value = mock_response
        
        service = ChatService()
        query = "What is Python?"
        context = ["Python is a programming language"]
        
        result = service.chat_with_context(query, context)
        
        assert result == "Test response with context"
    
    @patch('chat.completion')
    def test_chat_with_history(self, mock_completion):
        mock_message = Mock()
        mock_message.content = "Response"
        mock_choice = Mock()
        mock_choice.message = mock_message
        mock_response = Mock()
        mock_response.choices = [mock_choice]
        mock_completion.return_value = mock_response
        
        service = ChatService()
        query = "Follow up question"
        context = ["Context doc"]
        history = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"}
        ]
        
        result = service.chat_with_context(query, context, history)
        
        assert result == "Response"
        call_args = mock_completion.call_args
        messages = call_args[1]["messages"]
        assert len(messages) > 3


class TestRAGSystem:
    @patch('rag_system.EmbeddingService')
    @patch('rag_system.VectorStore')
    @patch('rag_system.ChatService')
    def test_index_documents(self, mock_chat_class, mock_store_class, mock_embed_class):
        mock_embed = Mock()
        mock_embed.embed_texts.return_value = [np.array([1, 2, 3])]
        mock_embed_class.return_value = mock_embed
        
        mock_store = Mock()
        mock_store_class.return_value = mock_store
        
        mock_chat = Mock()
        mock_chat_class.return_value = mock_chat
        
        rag = RAGSystem()
        docs = ["test document"]
        
        rag.index_documents(docs)
        
        mock_embed.embed_texts.assert_called_once()
        mock_store.add_documents.assert_called_once()
    
    @patch('rag_system.EmbeddingService')
    @patch('rag_system.VectorStore')
    @patch('rag_system.ChatService')
    def test_search(self, mock_chat_class, mock_store_class, mock_embed_class):
        mock_embed = Mock()
        mock_embed.embed_query.return_value = np.array([1, 2, 3])
        mock_embed_class.return_value = mock_embed
        
        mock_store = Mock()
        mock_store.search.return_value = [("doc1", 0.9, {})]
        mock_store_class.return_value = mock_store
        
        mock_chat = Mock()
        mock_chat_class.return_value = mock_chat
        
        rag = RAGSystem()
        results = rag.search("query")
        
        assert len(results) == 1
        assert results[0][0] == "doc1"
    
    @patch('rag_system.EmbeddingService')
    @patch('rag_system.VectorStore')
    @patch('rag_system.ChatService')
    def test_query(self, mock_chat_class, mock_store_class, mock_embed_class):
        mock_embed = Mock()
        mock_embed.embed_query.return_value = np.array([1, 2, 3])
        mock_embed_class.return_value = mock_embed
        
        mock_store = Mock()
        mock_store.search.return_value = [("doc1", 0.9, {})]
        mock_store_class.return_value = mock_store
        
        mock_chat = Mock()
        mock_chat.chat_with_context.return_value = "Answer"
        mock_chat_class.return_value = mock_chat
        
        rag = RAGSystem()
        answer, results = rag.query("question")
        
        assert answer == "Answer"
        assert len(results) == 1
    
    @patch('rag_system.EmbeddingService')
    @patch('rag_system.VectorStore')
    @patch('rag_system.ChatService')
    def test_save(self, mock_chat_class, mock_store_class, mock_embed_class):
        mock_embed = Mock()
        mock_embed_class.return_value = mock_embed
        
        mock_store = Mock()
        mock_store_class.return_value = mock_store
        
        mock_chat = Mock()
        mock_chat_class.return_value = mock_chat
        
        rag = RAGSystem()
        rag.save()
        
        mock_store.save.assert_called_once()
    
    @patch('rag_system.EmbeddingService')
    @patch('rag_system.VectorStore')
    @patch('rag_system.ChatService')
    def test_load(self, mock_chat_class, mock_store_class, mock_embed_class):
        mock_embed = Mock()
        mock_embed_class.return_value = mock_embed
        
        mock_store = Mock()
        mock_store.load.return_value = True
        mock_store_class.return_value = mock_store
        
        mock_chat = Mock()
        mock_chat_class.return_value = mock_chat
        
        rag = RAGSystem()
        result = rag.load()
        
        assert result is True
    
    @patch('rag_system.EmbeddingService')
    @patch('rag_system.VectorStore')
    @patch('rag_system.ChatService')
    def test_clear(self, mock_chat_class, mock_store_class, mock_embed_class):
        mock_embed = Mock()
        mock_embed_class.return_value = mock_embed
        
        mock_store = Mock()
        mock_store_class.return_value = mock_store
        
        mock_chat = Mock()
        mock_chat_class.return_value = mock_chat
        
        rag = RAGSystem()
        rag.clear()
        
        mock_store.clear.assert_called_once()
    
    @patch('rag_system.EmbeddingService')
    @patch('rag_system.VectorStore')
    @patch('rag_system.ChatService')
    def test_get_stats(self, mock_chat_class, mock_store_class, mock_embed_class):
        mock_embed = Mock()
        mock_embed_class.return_value = mock_embed
        
        mock_store = Mock()
        mock_store.get_stats.return_value = {
            "num_documents": 10,
            "embedding_dim": 768
        }
        mock_store_class.return_value = mock_store
        
        mock_chat = Mock()
        mock_chat_class.return_value = mock_chat
        
        rag = RAGSystem()
        stats = rag.get_stats()
        
        assert stats["num_documents"] == 10
        assert stats["embedding_dim"] == 768


class TestIntegration:
    def test_vector_store_roundtrip(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp:
            store1 = VectorStore(storage_path=tmp.name)
            docs = ["Machine learning is amazing", "Python is great"]
            norm1 = np.array([0.1, 0.2, 0.3]) / np.linalg.norm(np.array([0.1, 0.2, 0.3]))
            norm2 = np.array([0.4, 0.5, 0.6]) / np.linalg.norm(np.array([0.4, 0.5, 0.6]))
            embeddings = [norm1, norm2]
            metadata = [{"id": 1}, {"id": 2}]
            
            store1.add_documents(docs, embeddings, metadata)
            store1.save()
            
            store2 = VectorStore(storage_path=tmp.name)
            store2.load()
            
            assert len(store2.documents) == 2
            assert store2.metadata[0]["id"] == 1
            
            query = norm1
            results = store2.search(query, top_k=1)
            
            assert len(results) == 1
            assert results[0][0] == "Machine learning is amazing"
            
            os.unlink(tmp.name)
    
    @patch('embeddings.genai.Client')
    def test_embedding_normalization_maintains_similarity(self, mock_client_class):
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        service = EmbeddingService()
        
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([2.0, 0.0, 0.0])
        
        norm1 = service._normalize(vec1)
        norm2 = service._normalize(vec2)
        
        similarity = np.dot(norm1, norm2)
        
        assert similarity == pytest.approx(1.0)
