from rag_system import RAGSystem


def demo_rag_system():
    print("=" * 60)
    print("RAG Chat System Demo")
    print("=" * 60)
    
    print("\n1. Initializing RAG system...")
    rag = RAGSystem()
    
    print("2. Loading existing vector store...")
    if rag.load():
        print("   ✓ Vector store loaded successfully")
    else:
        print("   ✗ No existing vector store found")
        print("   Run 'python seed_data.py' first to create sample data")
        return
    
    stats = rag.get_stats()
    print(f"   - Documents indexed: {stats['num_documents']}")
    print(f"   - Embedding dimension: {stats['embedding_dim']}")
    
    print("\n" + "=" * 60)
    print("Testing Semantic Search (Retrieval)")
    print("=" * 60)
    
    queries = [
        "What is machine learning?",
        "Tell me about Python programming",
        "How do transformers work?"
    ]
    
    for query in queries:
        print(f"\n🔍 Query: '{query}'")
        results = rag.search(query, top_k=2)
        
        for i, (doc, score, meta) in enumerate(results):
            print(f"\n   Result {i+1} (similarity: {score:.4f}):")
            print(f"   {doc[:100]}...")
            if meta:
                print(f"   Metadata: {meta}")
    
    print("\n" + "=" * 60)
    print("Testing RAG Question Answering")
    print("=" * 60)
    
    print("\nNote: This will make API calls to OpenAI and Gemini")
    print("Make sure your API keys are set in the environment")
    
    try:
        question = "What is the difference between machine learning and deep learning?"
        print(f"\n❓ Question: {question}")
        print("\n⏳ Generating answer...")
        
        answer, sources = rag.query(question, top_k=3)
        
        print(f"\n💬 Answer:\n{answer}")
        
        print(f"\n📚 Sources used:")
        for i, (doc, score, meta) in enumerate(sources):
            print(f"\n   {i+1}. (similarity: {score:.4f})")
            print(f"      {doc[:150]}...")
    
    except Exception as e:
        print(f"\n⚠️  Error during question answering: {e}")
        print("   This is expected if API keys are not set")
    
    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  - Run 'streamlit run app.py' for the full web interface")
    print("  - Run 'pytest test_rag_system.py -v' to run tests")
    print("  - Add your own documents via the UI or seed_data.py")


if __name__ == "__main__":
    demo_rag_system()
