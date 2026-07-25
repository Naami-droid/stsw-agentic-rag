from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_xai import ChatXAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.schema import SimpleFileStore, ParentDocumentRetriever

load_dotenv()
llm=ChatXAI(
    model="grok-4.3"
)
# --- RETRIEVER SETUP ---
embeddings = HuggingFaceEmbeddings(model_name="all-mpnet-base-v2")

vector_store = Chroma(
    collection_name="stsw_safety_manual",
    embedding_function=embeddings,
    persist_directory="F:/data/projects/netflix_chatbot/sop_agent_project/chroma_db"
)

store = SimpleFileStore(r"F:\data\projects\netflix_chatbot\sop_agent_project\parent_storage")

retriever = ParentDocumentRetriever(
    vectorstore=vector_store,
    docstore=store,
    child_splitter=RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80),
)


# --- HELPERS ---
def _format_docs(docs: list[Document]) -> str:
    """Formats retrieved parent docs into a single context string for the LLM."""
    return "\n\n".join(
        f"[Page {d.metadata.get('page_number', '?')}]\n{d.page_content}"
        for d in docs
    )

def _extract_page_numbers(docs: list[Document]) -> list[int]:
    """Extracts unique sorted page numbers from retrieved docs for frontend use."""
    return sorted({
        d.metadata["page_number"]
        for d in docs
        if d.metadata.get("page_number")
    })


def run_retrieval(query: str) -> dict:
    """
    Runs retrieval for a query.
    Ensures a dictionary is ALWAYS returned to avoid subscriptable errors.
    """
    try:
        docs = retriever.invoke(query)
        
        if not docs:
            return {
                "context": "",
                "page_numbers": [],
                "has_context": False
            }

        return {
            "context": _format_docs(docs),
            "page_numbers": _extract_page_numbers(docs),
            "has_context": True
        }
        
    except Exception as e:
        # Log the actual error so you know WHY it failed
        print(f"CRITICAL RETRIEVAL ERROR: {e}")
        return {
            "context": "",
            "page_numbers": [],
            "has_context": False
        }


# --- LANGCHAIN TOOL (for agent / evaluation use) ---
# ... (Keep your imports and retriever setup as is) ...

@tool
def retrieve_safety_context(query: str) -> str:
    """
    SEARCH TOOL: Use this ONLY when the user asks about safety protocols, PPE, 
    regulations, or specific STSW document content. 
    DO NOT use this for greetings or general conversation.
    """
    result = run_retrieval(query)
    if not result["has_context"]:
        return "ERROR: The requested information was not found in the safety manual."
    
    return f"DATA FROM MANUAL (Pages {result['page_numbers']}):\n\n{result['context']}"