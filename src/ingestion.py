import os
import logging
import pymupdf4llm
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_xai import ChatXAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from schema import chunkSummary, SimpleFileStore, ParentDocumentRetriever

logging.basicConfig(level=logging.INFO)
load_dotenv()

# --- INGESTION CORE ---
summarizer_llm = ChatXAI(
    model="grok-4-1-fast-non-reasoning",
    temperature=0
)

Filename = r"F:\data\projects\netflix_chatbot\sop_agent_project\data\sops\2023-STSW-Safety-Manual.pdf"
output_dir = r"F:\data\projects\netflix_chatbot\sop_agent_project\extracted_images"
os.makedirs(output_dir, exist_ok=True)

def partition_PDF(Filename, output_dir):
    print("Extracting PDF with pymupdf4llm...")
    pages = pymupdf4llm.to_markdown(Filename, page_chunks=True)

    elements = []
    for i, page in enumerate(pages):
        text = page["text"].strip()
        if not text:
            continue
        elements.append(Document(
            page_content=text,
            metadata={"page_number": i + 1}
        ))

    print(f"Extraction complete — {len(elements)} pages.")
    return elements

# --- RETRIEVAL & INDEXING ---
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

def create_summaries_and_index(elements, retriever, summarizer_llm):
    docs_to_add = []
    structured_summarizer = summarizer_llm.with_structured_output(chunkSummary)

    for i, element in enumerate(elements):
        if not element.page_content or not element.page_content.strip():
            continue

        print(f"Summarizing Chunk {i+1}/{len(elements)} (Page {element.metadata['page_number']})...")
        summary_obj = structured_summarizer.invoke(
            f"Generate a dense safety summary for this section:{element.page_content}"
        )

        doc = Document(
            page_content=element.page_content,
            metadata={
                "summary":       summary_obj.summary_text,
                "primary_topic": summary_obj.primary_topic,
                "page_number":   element.metadata["page_number"],
                "hierarchy":     summary_obj.hierarchy_path
            }
        )
        docs_to_add.append(doc)

    retriever.add_documents(docs_to_add)


if __name__ == "__main__":
    print("Initializing Master Ingestion Engine...")

    # 1. Partition
    elements = partition_PDF(Filename, output_dir)

    # 2. Summarize and Vectorize
    print("Generating Summaries and Vectorizing (using Grok)...")
    create_summaries_and_index(elements, retriever, summarizer_llm)

    print("INGESTION COMPLETE. Your brain is now persistent and ready for queries.")