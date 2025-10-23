# RAG Chat System - Setup Instructions

## Prerequisites

1. Python 3.8 or higher
2. API Keys (set in environment variables):
   - `GEMINI_API_KEY` or `GOOGLE_API_KEY` - for Gemini embeddings
   - `OPENAI_API_KEY` - for OpenAI chat completions (gpt-4o-mini)

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- `streamlit` - Web UI framework
- `litellm` - Unified LLM API client
- `google-genai` - Gemini embeddings API
- `numpy` - Numerical operations
- `pytest` - Testing framework

## Step 2: Set Environment Variables

Make sure your API keys are set in your environment:

```bash
export GEMINI_API_KEY="your_gemini_api_key"
# OR
export GOOGLE_API_KEY="your_google_api_key"

export OPENAI_API_KEY="your_openai_api_key"
```

## Step 3: Seed the Vector Store

Run the seeding script to populate the vector store with sample documents:

```bash
python seed_data.py
```

This will:
- Create embeddings for sample documents about AI, ML, and Python
- Store them in `vector_store.pkl`
- Display statistics about the indexed documents
- Run a test search to verify everything works

Expected output:
```
Indexing documents...
Saving vector store...

Seeding complete!
Total documents: 15
Embedding dimension: 768
Storage path: vector_store.pkl

Testing search...
Top 3 results for 'What is machine learning?':
...
```

## Step 4: Run the Streamlit App

Start the web application:

```bash
streamlit run app.py
```

The app will open in your browser (usually at `http://localhost:8501`)

## Using the Application

### Tab 1: Chat
- Ask questions about the indexed documents
- The system will retrieve relevant context and generate answers
- View sources for each response
- Chat history is maintained for context-aware conversations

### Tab 2: Retrieval Test
- Test the semantic search functionality
- Enter queries and see matching documents with similarity scores
- Adjust the number of results returned
- Pure retrieval without chat generation

### Tab 3: Document Management
- Add new documents individually or in bulk
- Include metadata (category, topic, etc.)
- Save and clear the vector store
- Manage your document collection

### Tab 4: System Info
- View statistics (document count, dimensions, etc.)
- Check system configuration
- Monitor activity

## Running Tests

Run the test suite:

```bash
pytest test_rag_system.py -v
```

This will run unit tests with dummy data to verify all components work correctly.

## File Structure

```
.
├── requirements.txt       # Python dependencies
├── SETUP.md              # This file
├── app.py                # Streamlit web application
├── rag_system.py         # Main RAG system orchestrator
├── embeddings.py         # Gemini embedding service
├── vector_store.py       # In-memory vector storage
├── chat.py               # LiteLLM chat service
├── seed_data.py          # Script to populate initial data
├── test_rag_system.py    # Test suite
└── vector_store.pkl      # Pickled vector store (created after seeding)
```

## Troubleshooting

### API Key Issues
- Make sure environment variables are set correctly
- Check that keys have the correct permissions
- Verify keys are not expired

### Import Errors
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version: `python --version` (should be 3.8+)

### Vector Store Issues
- If `vector_store.pkl` is missing, run `python seed_data.py`
- To reset the store, delete `vector_store.pkl` and re-seed

### Port Already in Use
- Change the Streamlit port: `streamlit run app.py --server.port 8502`

## Customization

### Change Models
Edit the RAGSystem initialization in `app.py` or `seed_data.py`:

```python
rag = RAGSystem(
    embedding_model="gemini-embedding-001",  # Change embedding model
    chat_model="gpt-4o-mini",                # Change chat model
    embedding_dim=768                        # Change embedding dimension
)
```

### Add Your Own Documents
Use the Document Management tab in the UI or modify `seed_data.py` to include your own documents.

### Adjust Retrieval Parameters
In `rag_system.py`, modify the `query()` method to change:
- `top_k`: Number of documents to retrieve
- Temperature and other chat parameters in `chat.py`
