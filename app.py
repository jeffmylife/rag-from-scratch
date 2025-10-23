import streamlit as st
from typing import List
from rag_system import RAGSystem


st.set_page_config(page_title="RAG Chat System", layout="wide")

st.title("RAG Chat System")


@st.cache_resource
def get_rag_system():
    rag = RAGSystem(storage_path="vector_store.pkl")
    rag.load()
    return rag


rag_system = get_rag_system()


tab1, tab2, tab3, tab4 = st.tabs(["Chat", "Retrieval Test", "Document Management", "System Info"])


with tab1:
    st.header("RAG Chat")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if "sources" in message:
                with st.expander("View Sources"):
                    for i, (doc, score, meta) in enumerate(message["sources"]):
                        st.write(f"**Source {i+1}** (similarity: {score:.4f})")
                        st.write(doc)
                        if meta:
                            st.write(f"Metadata: {meta}")
                        st.divider()
    
    if prompt := st.chat_input("Ask a question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.write(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Searching and generating response..."):
                chat_history = [
                    {"role": msg["role"], "content": msg["content"]}
                    for msg in st.session_state.messages[:-1]
                    if msg["role"] in ["user", "assistant"]
                ][-6:]
                
                answer, sources = rag_system.query(prompt, top_k=3, chat_history=chat_history)
                
                st.write(answer)
                
                with st.expander("View Sources"):
                    for i, (doc, score, meta) in enumerate(sources):
                        st.write(f"**Source {i+1}** (similarity: {score:.4f})")
                        st.write(doc)
                        if meta:
                            st.write(f"Metadata: {meta}")
                        st.divider()
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })
    
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()


with tab2:
    st.header("Retrieval Test")
    st.write("Test the semantic search functionality by searching for documents.")
    
    search_query = st.text_input("Enter search query:", key="search_query")
    
    col1, col2 = st.columns([1, 4])
    with col1:
        top_k = st.number_input("Number of results:", min_value=1, max_value=20, value=5)
    
    if st.button("Search", type="primary"):
        if search_query:
            with st.spinner("Searching..."):
                results = rag_system.search(search_query, top_k=top_k)
                
                if results:
                    st.success(f"Found {len(results)} results")
                    
                    for i, (doc, score, meta) in enumerate(results):
                        with st.container():
                            st.subheader(f"Result {i+1}")
                            col1, col2 = st.columns([3, 1])
                            with col1:
                                st.write(doc)
                            with col2:
                                st.metric("Similarity", f"{score:.4f}")
                            if meta:
                                st.write(f"**Metadata:** {meta}")
                            st.divider()
                else:
                    st.warning("No results found")
        else:
            st.warning("Please enter a search query")
    
    st.subheader("Example Queries")
    st.write("Try searching for topics in your document collection to see semantic similarity in action.")


with tab3:
    st.header("Document Management")
    
    st.subheader("Add Documents")
    
    doc_input_method = st.radio("Input method:", ["Text Area", "Bulk Upload"])
    
    if doc_input_method == "Text Area":
        new_doc = st.text_area("Enter document text:", height=150)
        metadata_input = st.text_input("Metadata (optional, as key:value pairs, comma-separated):")
        
        if st.button("Add Document"):
            if new_doc:
                metadata = {}
                if metadata_input:
                    try:
                        for pair in metadata_input.split(","):
                            k, v = pair.split(":")
                            metadata[k.strip()] = v.strip()
                    except:
                        st.error("Invalid metadata format. Use key:value,key:value")
                        metadata = {}
                
                with st.spinner("Indexing document..."):
                    rag_system.index_documents([new_doc], [metadata] if metadata else None)
                    rag_system.save()
                    st.success("Document added successfully!")
                    st.cache_resource.clear()
            else:
                st.warning("Please enter document text")
    
    else:
        bulk_text = st.text_area(
            "Enter multiple documents (one per line):",
            height=200,
            placeholder="Document 1\nDocument 2\nDocument 3"
        )
        
        if st.button("Add Documents (Bulk)"):
            if bulk_text:
                documents = [doc.strip() for doc in bulk_text.split("\n") if doc.strip()]
                
                with st.spinner(f"Indexing {len(documents)} documents..."):
                    rag_system.index_documents(documents)
                    rag_system.save()
                    st.success(f"Added {len(documents)} documents successfully!")
                    st.cache_resource.clear()
            else:
                st.warning("Please enter documents")
    
    st.divider()
    
    st.subheader("Storage Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Save Vector Store", type="primary"):
            rag_system.save()
            st.success("Vector store saved!")
    
    with col2:
        if st.button("Clear All Documents", type="secondary"):
            if st.session_state.get("confirm_clear", False):
                rag_system.clear()
                rag_system.save()
                st.success("All documents cleared!")
                st.session_state.confirm_clear = False
                st.cache_resource.clear()
            else:
                st.session_state.confirm_clear = True
                st.warning("Click again to confirm clearing all documents")


with tab4:
    st.header("System Information")
    
    stats = rag_system.get_stats()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Documents", stats['num_documents'])
    
    with col2:
        st.metric("Embedding Dimension", stats['embedding_dim'])
    
    with col3:
        st.metric("Storage Path", stats['storage_path'])
    
    st.divider()
    
    st.subheader("Configuration")
    
    config_data = {
        "Embedding Model": "gemini-embedding-001",
        "Chat Model": "gpt-4o-mini",
        "Embedding Dimension": 768,
        "Storage Type": "Pickle File (In-Memory)"
    }
    
    for key, value in config_data.items():
        st.write(f"**{key}:** {value}")
    
    st.divider()
    
    st.subheader("Recent Activity")
    if st.session_state.messages:
        st.write(f"Total chat messages: {len(st.session_state.messages)}")
    else:
        st.write("No chat activity yet")


st.sidebar.title("About")
st.sidebar.info(
    """
    **RAG Chat System**
    
    This system combines:
    - **Gemini** embeddings for semantic search
    - **LiteLLM** for chat completions
    - **Vector storage** for document retrieval
    
    **Features:**
    - Semantic document search
    - Context-aware chat
    - Document management
    - Real-time statistics
    """
)

st.sidebar.divider()

st.sidebar.subheader("Quick Actions")
if st.sidebar.button("Reload System"):
    st.cache_resource.clear()
    st.rerun()
