import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

# --- CONFIGURATION ---
API_KEY = "IzaSyAFAEwVkxTSR6vGd7zuweoFcQmH26Zf5yY"
os.environ["GOOGLE_API_KEY"] = API_KEY

def build_vector_store():
    """Reads the WHO text file and builds a searchable AI database."""
    try:
        # 1. Load the WHO Guidelines
        if not os.path.exists("who_guidelines.txt"):
            print("Error: 'who_guidelines.txt' not found.")
            return False
            
        loader = TextLoader("who_guidelines.txt", encoding='utf-8')
        documents = loader.load()

        # 2. Split text intelligently (keeps related sections together)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800, 
            chunk_overlap=100,
            separators=["\n\n", "SECTION", "\n"]
        )
        texts = text_splitter.split_documents(documents)

        # 3. Create Search Index
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vectorstore = FAISS.from_documents(texts, embeddings)
        
        # 4. Save Index Locally
        vectorstore.save_local("faiss_index")
        return True
    
    except Exception as e:
        print(f"Error building RAG: {e}")
        return False

def get_rag_context(query):
    """Searches the WHO database for relevant advice."""
    try:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        # allow_dangerous_deserialization=True is required for local FAISS loading
        new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        
        # Get top 3 most relevant sections
        docs = new_db.similarity_search(query, k=3)
        return "\n\n".join([d.page_content for d in docs])
        
    except Exception as e:
        print(f"RAG Search Error: {e}")
        return "Standard WHO guidelines apply. Consult a doctor."