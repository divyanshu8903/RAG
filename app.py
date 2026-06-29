import streamlit as st
import os
from backend import process_inputs, initialize_vector_store, create_rag_chain

st.set_page_config(page_title="Mistral RAG Copilot", page_icon="🤖", layout="wide")
st.title("🤖 Mistral Multimodal RAG Copilot")

# Initialize Session State Variables
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # Stores full LangChain message history
if "display_history" not in st.session_state:
    st.session_state.display_history = []  # Stores messages for UI rendering
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

# --- SIDEBAR: Document Ingestion Panel ---
with st.sidebar:
    st.header("📁 Knowledge Sources")
    
    # 1. File Upload Processing
    uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    
    # 2. Web URL Inputs
    url_input = st.text_area("Enter Website URLs (One per line)")
    urls = url_input.split("\n") if url_input else []
    
    # 3. Activation Action Button
    if st.button("Build Knowledge Base", use_container_width=True):
        if not uploaded_files and not url_input.strip():
            st.warning("Please upload a PDF or enter a valid URL first!")
        else:
            with st.spinner("Processing documents, generating embeddings..."):
                # Save uploaded bytes temporarily to pass paths to PyPDF
                temp_paths = []
                if uploaded_files:
                    os.makedirs("temp_uploads", exist_ok=True)
                    for file in uploaded_files:
                        path = os.path.join("temp_uploads", file.name)
                        with open(path, "wb") as f:
                            f.write(file.getbuffer())
                        temp_paths.append(path)
                
                # Run through the backend processing pipeline
                chunks = process_inputs(temp_paths, urls)
                if chunks:
                    retriever = initialize_vector_store(chunks)
                    st.session_state.rag_chain = create_rag_chain(retriever)
                    st.success("Knowledge Base Synced Successfully!")
                else:
                    st.error("Failed to extract content from inputs.")

# --- MAIN SECTION: Chat Window Interface ---
# Render past conversations
for msg in st.session_state.display_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User prompt field
if user_query := st.chat_input("Ask a question about your documents..."):
    # Render user query instantly
    st.session_state.display_history.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)
        
    # Generate assistant answer if backend is initialized
    if st.session_state.rag_chain is None:
        with st.chat_message("assistant"):
            err_msg = "Please load documents in the sidebar before asking questions."
            st.markdown(err_msg)
            st.session_state.display_history.append({"role": "assistant", "content": err_msg})
    else:
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            with st.spinner("Thinking..."):
                # Fire query down the chain route
                response = st.session_state.rag_chain.invoke({
                    "input": user_query,
                    "chat_history": st.session_state.chat_history
                })
                
                answer = response["answer"]
                response_placeholder.markdown(answer)
                
                # Append back to memory blocks
                st.session_state.chat_history.extend([
                    ("human", user_query),
                    ("assistant", answer)
                ])
                st.session_state.display_history.append({"role": "assistant", "content": answer})