# 🤖 Mistral Multimodal RAG Copilot

An enterprise-grade, conversational **Retrieval-Augmented Generation (RAG)** application built with **Streamlit**, **LangChain (v1.0+)**, and **Mistral AI**. This application enables users to upload local PDF files and input website URLs, process their semantic content into an optimized local vector space, and engage in context-aware conversations that cleanly preserve full chat memory.

---

## 🏗️ Technical Architecture Blueprint

The application executes through a multi-stage data orchestration pipeline split cleanly between a modular backend logic engine and a stateful frontend interface:

1. **Ingestion Pipeline:** Uses `PyPDFLoader` to extract unstructured layout blocks from binary PDFs, alongside `WebBaseLoader` (leveraging `BeautifulSoup4`) to clean and fetch plaintext nodes from web structures.
2. **Chunking Strategy:** Implements `RecursiveCharacterTextSplitter` running an optimized configuration (`chunk_size=1000`, `chunk_overlap=200`) to guarantee contextual continuity across semantic boundaries.
3. **Vector Vectorization:** Couples `MistralAIEmbeddings` via the `mistral-embed` production model with an in-memory `Chroma` instance to execute fast cosine-similarity indexing.
4. **Contextual Memory Realignment:** Employs `create_history_aware_retriever` to programmatically rewrite user follow-up questions (e.g., *"What was its revenue?"*) into self-contained search terms using past dialogue history before hitting the vector indexes.

---

## 📂 Project Directory Structure

Ensure your project root strictly follows the modular pattern below:

```text
mistral-rag-app/
├── .env                  # Protected environment file containing API tokens
├── .gitignore            # Git exclusion definitions (Crucial for workspace cleanliness)
├── requirements.txt      # Production-pinned package dependency matrix
├── rag_backend.py        # Core RAG engine logic (Parsing, Vectorization, Chains)
└── app.py                # Stateful Streamlit UI interface & session router

# Generate the virtual environment
python -m venv venv

# Activate the virtual environment
# On Mac/Linux:
source venv/bin/activate
# On Windows (Command Prompt):
venv\Scripts\activate

Install the verified production dependency list via pip:
pip install -r requirements.txt

Create a secure .env file in your root folder right next to your files to hold your access criteria:
MISTRAL_API_KEY="your_actual_mistral_production_api_key_here"

To run the app locally, call the Streamlit daemon from your active terminal session:
streamlit run app.py
