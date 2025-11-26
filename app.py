import streamlit as st
import pandas as pd
from typing import List
from langchain_core.documents import Document

# Import functions from your backend_utils.py file
from backend_utils import (
    process_uploaded_files, 
    create_vector_store, 
    get_rag_response, 
    generate_theme_insights
)

# --- Streamlit Configuration ---
st.set_page_config(layout="wide", page_title="ThemeMiner: Gen-AI Document Analysis")
st.title("🤖 ThemeMiner: Gen-AI Document Analysis")

# --- Initialize Session State ---
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'processed_documents' not in st.session_state:
    st.session_state.processed_documents = []
if 'theme_insights' not in st.session_state:
    st.session_state.theme_insights = []


# --- Sidebar: Document Processing and Theme Identification ---
with st.sidebar:
    st.header("Upload & Analysis")
    
    # 1. File Upload (RESTRICTED to PDF and TXT)
    uploaded_files = st.file_uploader(
        "Upload Documents (PDF, TXT only)", 
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    # 2. Theme Clustering Slider
    n_clusters = 4
    if uploaded_files:
        st.subheader("Theme Identification Settings")
        n_clusters = st.slider(
            "Number of Themes (Clusters)", 
            min_value=2, 
            max_value=10, 
            value=4, 
            step=1,
            key="n_clusters"
        )

        # 3. Processing Button
        if st.button("Process Documents & Start Chat", use_container_width=True, type="primary"):
            if uploaded_files:
                # Reset state variables before processing new files
                st.session_state.messages = []
                st.session_state.processed_documents = []
                st.session_state.theme_insights = []
                st.session_state.vectorstore = None

                with st.spinner("Processing documents..."):
                    documents = process_uploaded_files(uploaded_files)
                
                if documents:
                    # Create Vector Store
                    st.session_state.vectorstore = create_vector_store(documents)
                    st.session_state.processed_documents = documents
                    
                    # Generate Themes
                    if st.session_state.vectorstore:
                        st.session_state.theme_insights = generate_theme_insights(documents, n_clusters)
                else:
                    st.warning("No text extracted from uploaded files.")
            else:
                st.warning("Please upload documents first.")
    
        
    # 4. Clear Button
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- Main Content: Theme Insights & Chat ---

# 1. Display Theme Insights
if st.session_state.theme_insights:
    st.header("📊 Document Themes & Insights")
    num_themes = len(st.session_state.theme_insights)
    num_cols = min(num_themes, 4) 
    cols = st.columns(num_cols)
    
    for i, (theme_name, summary) in enumerate(st.session_state.theme_insights):
        with cols[i % num_cols]:
            with st.container(border=True):
                st.subheader(f"Theme {i+1}: {theme_name}")
                st.write(summary)
    st.divider()


# 2. Chat Interface
st.header("💬 Document Chatbot")

# Display chat messages (History)
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display citations for assistant messages if source data exists
        if message["role"] == "assistant" and "raw_sources" in message and message["raw_sources"]:
            
            raw_sources: List[Document] = message["raw_sources"]
            
            # Map sources to sequential IEEE style numbers (only unique source/page combinations)
            unique_sources = {}
            for doc in raw_sources:
                source_key = (doc.metadata.get('source', 'Unknown'), doc.metadata.get('page', 'Unknown'))
                if source_key not in unique_sources:
                    unique_sources[source_key] = doc

            citations_data = []
            
            for i, (source_key, doc) in enumerate(unique_sources.items()):
                doc_filename = source_key[0].split('/')[-1]
                page_number = source_key[1]
                
                citations_data.append({
                    "Reference No.": f"[{i + 1}]", # IEEE Style
                    "Document ID": doc_filename,
                    "Location": f"Page {page_number}",
                    "Relevant Snippet": doc.page_content[:150] + "..." # Snippet for context
                })

            st.subheader("🧾 Source References (IEEE Format)")
            
            st.dataframe(
                pd.DataFrame(citations_data),
                use_container_width=True,
                hide_index=True
            )


# 3. Handle New User Input
if prompt := st.chat_input("Ask a question about the documents..."):
    
    # Check if vector store is ready
    if st.session_state.vectorstore is None:
        st.error("Please process documents first using the sidebar controls.")
        # Do not add to message history if not processed
    else:
        # Step 1: Add user message to state
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message immediately
        with st.chat_message("user"):
            st.markdown(prompt)

        # Step 2: Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Call RAG function - 'prompt' is guaranteed to be a valid string here
                response, raw_sources = get_rag_response(prompt, st.session_state.vectorstore)
            
            # Step 3: Store assistant message and sources
            message_data = {
                "role": "assistant", 
                "content": response, 
                "raw_sources": raw_sources
            }
            st.session_state.messages.append(message_data)
            
            # Step 4: Rerun to display the complete message with citations
            st.rerun()