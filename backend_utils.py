import os
import tempfile
import shutil
from dotenv import load_dotenv
import streamlit as st
import numpy as np
from typing import List, Tuple

# LangChain Imports
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredImageLoader
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from sklearn.cluster import KMeans

# --- Environment Setup ---
load_dotenv()
GROQ_MODEL = "llama-3.1-8b-instant" 
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# --- Core Functions ---

def process_uploaded_files(uploaded_files: List[st.runtime.uploaded_file_manager.UploadedFile]) -> List[Document]:
    """
    Loads, splits, and processes only PDF and TXT files using a safe temporary directory.
    """
    all_documents = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    for file in uploaded_files:
        # Skip files that are not PDF or Text
        if file.type not in ["application/pdf", "text/plain"]:
             continue
             
        with tempfile.TemporaryDirectory() as temp_dir: 
            temp_file_path = os.path.join(temp_dir, file.name)
            
            # Save uploaded file temporarily
            try:
                with open(temp_file_path, "wb") as f:
                    f.write(file.getvalue())
            except Exception as e:
                st.error(f"Error saving file {file.name} temporarily: {e}")
                continue 

            # Determine loader based on file type
            if file.type == "application/pdf":
                loader = PyPDFLoader(temp_file_path)
            else:
                loader = TextLoader(temp_file_path, encoding='utf-8')

            try:
                # Load documents
                documents = loader.load()
                
                # Update metadata for clear citation mapping
                for doc in documents:
                    doc.metadata["source"] = file.name 
                    if 'page_number' in doc.metadata:
                         doc.metadata['page'] = doc.metadata.pop('page_number')
                    if 'page' not in doc.metadata:
                         doc.metadata['page'] = 1 
                    else:
                         doc.metadata['page'] = int(doc.metadata['page'])

                all_documents.extend(text_splitter.split_documents(documents))

            except Exception as e:
                st.error(f"Error processing file {file.name}: {e}")

    return all_documents


def create_vector_store(documents: List[Document]) -> Chroma:
    """Creates a Chroma vector store from documents."""
    st.info("Embedding documents... This may take a moment.")
    try:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = Chroma.from_documents(documents, embeddings)
        st.success("Documents successfully embedded and stored in Vector Store.")
        return vectorstore
    except Exception as e:
        st.error(f"Error creating vector store: {e}")
        return None


def get_rag_response(query: str, vectorstore: Chroma) -> Tuple[str, List[Document]]:
    """Generates LLM response using Retrieval-Augmented Generation."""
    if not GROQ_API_KEY:
        return "Error: GROQ_API_KEY not set in .env file.", []
    
    # --- LLM Setup ---
    llm = ChatGroq(
        temperature=0.0,
        model_name=GROQ_MODEL,
        api_key=GROQ_API_KEY
    )

    # --- Prompt Setup ---
    # We use {context} and {question} which are standard for RetrievalQA
    template = """
    You are an expert Q&A system. Use the following pieces of context to answer the user's question.
    For every statement that uses information from the context, you MUST add a citation at the end. 
    The citation should be in strict IEEE format: [Number]. Start counting citations from [1].

    Context:
    {context}

    Question: {question}

    Answer with citations in IEEE format:
    """
    
    # Use from_template to automatically detect input variables ['context', 'question']
    QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

    # --- RetrievalQA Chain ---
    qa_chain = RetrievalQA.from_chain_type(
        llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(),
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT},
    )

    # Invoke the chain
    # We pass the query as "query" key, RetrievalQA maps it to "question" in the prompt automatically
    result = qa_chain.invoke({"query": query})
    
    response = result["result"]
    raw_sources = result["source_documents"]
    
    return response, raw_sources


def generate_theme_insights(documents: List[Document], n_clusters: int) -> List[Tuple[str, str]]:
    """Clusters documents by theme using KMeans on embeddings and summarizes with LLM."""
    if not GROQ_API_KEY:
        st.error("GROQ_API_KEY not set. Cannot run theme identification.")
        return []
    
    st.info(f"Generating themes by clustering into {n_clusters} groups...")
    
    embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    document_contents = [doc.page_content for doc in documents]
    vectors = embeddings_model.embed_documents(document_contents)
    
    if not vectors:
        st.error("Could not generate embeddings for clustering.")
        return []

    # Perform KMeans Clustering
    X = np.array(vectors)
    try:
        real_n_clusters = min(n_clusters, len(X))
        if real_n_clusters < n_clusters:
             st.warning(f"Only {len(X)} chunks available. Reducing clusters to {real_n_clusters}.")
             
        kmeans = KMeans(n_clusters=real_n_clusters, random_state=42, n_init=10)
        kmeans.fit(X)
        
        clusters = {i: [] for i in range(real_n_clusters)}
        for i, label in enumerate(kmeans.labels_):
            clusters[label].append(documents[i])
    
    except ValueError as e:
        st.error(f"Clustering error: {e}. Try reducing the number of themes or uploading more content.")
        return []

    # Summarize clusters
    llm_groq = ChatGroq(model_name=GROQ_MODEL, temperature=0.0, api_key=GROQ_API_KEY)
    theme_insights = []
    
    for cluster_id in range(real_n_clusters):
        if not clusters[cluster_id]:
            continue

        top_chunks = clusters[cluster_id][:5] 
        theme_context = "\n---\n".join([f"Document: {d.metadata.get('source', 'N/A')}, Page: {d.metadata.get('page', 'N/A')}\nContent: {d.page_content}" for d in top_chunks])
        
        theme_prompt = f"""
        Analyze the following text excerpts which have been grouped into a single theme.
        Context (Top 5 excerpts for this theme): {theme_context}
        Based ONLY on the context provided, perform two tasks:
        1. **Theme Name:** Create a concise (5 words max) and accurate title for this recurring theme.
        2. **Summary:** Provide a brief (3-4 sentence) summary of the key findings and recurring ideas within this theme.
        Format your response strictly as:
        Theme Name: [Your Theme Name]
        Summary: [Your Summary]
        """

        try:
            response = llm_groq.invoke(theme_prompt).content
            
            name_line = [line for line in response.split('\n') if line.startswith('Theme Name:')]
            summary_line = [line for line in response.split('\n') if line.startswith('Summary:')]
            
            theme_name = name_line[0].replace('Theme Name:', '').strip() if name_line else f"Theme {cluster_id + 1}"
            theme_summary = summary_line[0].replace('Summary:', '').strip() if summary_line else "Could not summarize theme content."
            
            theme_insights.append((theme_name, theme_summary))

        except Exception as e:
            theme_insights.append((f"Theme {cluster_id + 1}", f"Error summarizing theme: {e}"))

    st.success("Theme identification and summarization complete.")
    return theme_insights