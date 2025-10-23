from rag_system import RAGSystem


def seed_sample_data():
    rag = RAGSystem()
    
    sample_documents = [
        "Python is a high-level, interpreted programming language known for its simple syntax and readability. It was created by Guido van Rossum and first released in 1991.",
        "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing algorithms that can access data and use it to learn for themselves.",
        "Neural networks are computing systems inspired by biological neural networks in animal brains. They consist of interconnected nodes (neurons) that work together to process information.",
        "Natural language processing (NLP) is a branch of AI that helps computers understand, interpret, and manipulate human language. It bridges the gap between human communication and computer understanding.",
        "Deep learning is a subset of machine learning that uses neural networks with multiple layers. These deep neural networks can learn complex patterns in large amounts of data.",
        "Transformers are a type of neural network architecture that revolutionized NLP. They use self-attention mechanisms to process sequential data more effectively than previous architectures.",
        "Retrieval-Augmented Generation (RAG) combines information retrieval with text generation. It retrieves relevant documents from a knowledge base and uses them to generate more accurate and contextual responses.",
        "Vector embeddings are numerical representations of data that capture semantic meaning. Similar items have similar embedding vectors, making them useful for search and recommendation systems.",
        "Streamlit is an open-source Python library that makes it easy to create custom web apps for machine learning and data science projects. It allows developers to turn data scripts into shareable web apps in minutes.",
        "API keys are authentication credentials used to access APIs. They should be kept secure and never exposed in public code repositories to prevent unauthorized access.",
        "The Python ecosystem includes many powerful libraries for data science: NumPy for numerical computing, Pandas for data manipulation, Matplotlib for visualization, and Scikit-learn for machine learning.",
        "Large Language Models (LLMs) like GPT are trained on vast amounts of text data and can generate human-like text, answer questions, and perform various language tasks with impressive accuracy.",
        "Cosine similarity is a metric used to measure how similar two vectors are. It's particularly useful in NLP for comparing document embeddings and finding semantically similar texts.",
        "Prompt engineering is the practice of designing effective prompts to get desired outputs from language models. Good prompts can significantly improve the quality and relevance of model responses.",
        "Data preprocessing is a crucial step in machine learning that involves cleaning, transforming, and organizing raw data. It can include handling missing values, normalizing data, and encoding categorical variables.",
    ]
    
    metadata = [
        {"category": "programming", "topic": "python"},
        {"category": "ai", "topic": "machine-learning"},
        {"category": "ai", "topic": "neural-networks"},
        {"category": "ai", "topic": "nlp"},
        {"category": "ai", "topic": "deep-learning"},
        {"category": "ai", "topic": "transformers"},
        {"category": "ai", "topic": "rag"},
        {"category": "ai", "topic": "embeddings"},
        {"category": "tools", "topic": "streamlit"},
        {"category": "security", "topic": "authentication"},
        {"category": "programming", "topic": "python"},
        {"category": "ai", "topic": "llm"},
        {"category": "ai", "topic": "similarity"},
        {"category": "ai", "topic": "prompt-engineering"},
        {"category": "ai", "topic": "data-science"},
    ]
    
    print("Indexing documents...")
    rag.index_documents(sample_documents, metadata)
    
    print("Saving vector store...")
    rag.save()
    
    stats = rag.get_stats()
    print(f"\nSeeding complete!")
    print(f"Total documents: {stats['num_documents']}")
    print(f"Embedding dimension: {stats['embedding_dim']}")
    print(f"Storage path: {stats['storage_path']}")
    
    print("\nTesting search...")
    results = rag.search("What is machine learning?", top_k=3)
    print(f"\nTop 3 results for 'What is machine learning?':")
    for i, (doc, score, meta) in enumerate(results):
        print(f"\n{i+1}. Score: {score:.4f}")
        print(f"   Doc: {doc[:100]}...")
        print(f"   Meta: {meta}")


if __name__ == "__main__":
    seed_sample_data()
