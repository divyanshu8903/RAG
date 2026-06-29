import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Load environment variables
load_dotenv()
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

def process_inputs(pdf_paths, urls):
    """Loads documents from PDFs and URLs, splits them into chunks, and returns them."""
    documents = []
    
    # 1. Load PDFs
    for pdf_path in pdf_paths:
        if os.path.exists(pdf_path):
            loader = PyPDFLoader(pdf_path)
            documents.extend(loader.load())
            
    # 2. Load Web Pages (using bs4 internally via WebBaseLoader)
    if urls:
        valid_urls = [u.strip() for u in urls if u.strip()]
        if valid_urls:
            loader = WebBaseLoader(valid_urls)
            documents.extend(loader.load())
            
    if not documents:
        return None

    # 3. Text Splitting
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    return chunks

def initialize_vector_store(chunks):
    """Embeds the text chunks and initializes a local ephemeral Chroma DB."""
    embeddings = MistralAIEmbeddings(mistral_api_key=MISTRAL_API_KEY, model="mistral-embed")
    # For a persistent DB on disk, you can add set: persist_directory="./chroma_db"
    vector_store = Chroma.from_documents(chunks, embeddings)
    return vector_store.as_retriever(search_kwargs={"k": 3})

def create_rag_chain(retriever):
    """Creates a conversational RAG chain that handles history contextualization."""
    llm = ChatMistralAI(mistral_api_key=MISTRAL_API_KEY, model="mistral-small-latest", temperature=0.2)
    
    # Contextualize Question: Rewrites the latest question if it references past history
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)
    
    # Answer Question Prompt
    system_prompt = (
        "You are an expert assistant answering questions based strictly on the provided context.\n\n"
        "Context:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    # Combine everything into a single operational chain
    return create_retrieval_chain(history_aware_retriever, question_answer_chain)