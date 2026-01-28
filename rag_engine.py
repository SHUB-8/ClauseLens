import os
import shutil
import uuid
import pickle
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.retrievers import BM25Retriever

# --- Configuration ---
MODEL_NAME = "qwen2.5:3b"
EMBEDDING_MODEL = "nomic-embed-text"
PERSIST_DIRECTORY = "./vector_store"

# --- Globals for Session Management ---
store = {}  # In-memory store for chat histories

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

def reciprocal_rank_fusion(results_list: list[list[Document]], k: int = 60) -> list[Document]:
    """Reciprocal Rank Fusion (RRF) implementation."""
    fused_scores = {}
    doc_map = {}
    
    for results in results_list:
        for rank, doc in enumerate(results):
            # Use metadata source + page + content hash as unique key to prevent collisions
            doc_id = f"{doc.metadata.get('source', '')}-{doc.metadata.get('page', 0)}-{hash(doc.page_content)}"
            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0
                doc_map[doc_id] = doc
            fused_scores[doc_id] += 1 / (rank + k)
    
    sorted_docs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_map[doc_id] for doc_id, _ in sorted_docs]


class ClauseLensEngine:
    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self.llm = ChatOllama(model=MODEL_NAME, temperature=0)
        self.embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        self.vector_store_path = os.path.join(PERSIST_DIRECTORY, session_id)
        self.bm25_path = os.path.join(self.vector_store_path, "bm25.pkl")
        
        # Load existing index if available
        self.vector_store = None
        self.bm25_retriever = None
        self.faiss_retriever = None
        self.load_index()

    def load_index(self):
        """Loads index from disk if it exists for this session."""
        if os.path.exists(self.vector_store_path) and os.path.exists(os.path.join(self.vector_store_path, "index.faiss")):
            try:
                self.vector_store = FAISS.load_local(
                    self.vector_store_path, 
                    self.embeddings, 
                    allow_dangerous_deserialization=True
                )
                self.faiss_retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})
                
                if os.path.exists(self.bm25_path):
                    with open(self.bm25_path, "rb") as f:
                        self.bm25_retriever = pickle.load(f)
                return True
            except Exception as e:
                print(f"Error loading index: {e}")
                return False
        return False

    def ingest_file(self, file_path):
        """Ingests file and saves index to disk."""
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        splits = text_splitter.split_documents(docs)

        # Create/Update FAISS Index
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(splits, self.embeddings)
        else:
            self.vector_store.add_documents(splits)
        
        # Recover all documents from vector store to rebuild BM25 correctly
        stored_docs = list(self.vector_store.docstore._dict.values())
        self.bm25_retriever = BM25Retriever.from_documents(stored_docs)
        self.bm25_retriever.k = 4

        self.faiss_retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})
        
        # Save to disk
        if not os.path.exists(self.vector_store_path):
            os.makedirs(self.vector_store_path)
            
        self.vector_store.save_local(self.vector_store_path)
        with open(self.bm25_path, "wb") as f:
            pickle.dump(self.bm25_retriever, f)
            
        return len(splits)

    def clear_session(self):
        """Deletes the stored index for this session."""
        if os.path.exists(self.vector_store_path):
            shutil.rmtree(self.vector_store_path)
        if self.session_id in store:
            del store[self.session_id]
        self.vector_store = None
        self.bm25_retriever = None
        self.faiss_retriever = None

    def hybrid_retrieve(self, query: str) -> list[Document]:
        if not self.bm25_retriever or not self.faiss_retriever:
            return []
        bm25_results = self.bm25_retriever.invoke(query)
        faiss_results = self.faiss_retriever.invoke(query)
        return reciprocal_rank_fusion([bm25_results, faiss_results])[:5]

    def get_chain(self):
        if not self.vector_store:
            raise ValueError("Indexed document not found. Please upload a PDF.")

        # Updated Template with Chat History Support
        template = """You are an expert financial analyst. Answer the user's question based on the context.
        Quote specific numbers/clauses.
        
        History:
        {history}
        
        Context:
        {context}

        Question:
        {question}

        Answer:"""

        prompt = ChatPromptTemplate.from_template(template)

        # Chain with History
        chain = (
            {
                "context": RunnableLambda(self.hybrid_retrieve), 
                "question": RunnablePassthrough(),
                "history": RunnableLambda(lambda x: get_session_history(self.session_id).messages) # Just get messages for prompt
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        return chain

    def update_history(self, role, content):
        history = get_session_history(self.session_id)
        if role == "user":
            history.add_user_message(content)
        else:
            history.add_ai_message(content)
