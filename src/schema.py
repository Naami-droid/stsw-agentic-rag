from pydantic import BaseModel, Field
from typing import List, Optional, Sequence, Iterator

import pickle, os
import uuid
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.stores import BaseStore


class chunkSummary(BaseModel):
    """Schema for a processed chunk from the STSW Safety Manual."""
    summary_text: str = Field(
        description="A dense, keyword rich summary of the safety protocol for this chunk."
    )
    primary_topic: str = Field(
        description="The main safety category (e.g. Fall Protection, PPE, Administration."
    )
    hierarchy_path: str = Field(
        description="The breadcrumb path (e.g. Administration > Visitors > Site Checklist)."
    )
    is_technical_instruction: str = Field(
        description="True if this chunk contains a direct rule or procedure (SOP), False if boilerplate."
    )
    key_entities: List[str] = Field(
        description="List of specific hazards, roles or hazards mentioned (e.g. 'Safety Manager', 'Scaffold', 'OSHA')."
    )
    page_reference: int = Field(
        description="The physical page number from the pdf."
    )
    visual_description: Optional[str] = Field(
        default=None,
        description="If this was a vision rag processed page, a description of the chart or table layout."
    )

class ParentDocumentRetriever(BaseRetriever):
    vectorstore: object
    docstore: object
    child_splitter: object

    class Config:
        arbitrary_types_allowed = True    # ADD THIS

    def add_documents(self, docs: List[Document]):
        for doc in docs:
            parent_id = str(uuid.uuid4())
            self.docstore.mset([(parent_id, doc)])
            children = self.child_splitter.split_documents([doc])
            for child in children:
                child.metadata["parent_id"] = parent_id
                child.page_content = doc.metadata.get("summary", child.page_content)
            self.vectorstore.add_documents(children)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        child_docs = self.vectorstore.similarity_search(query, k=5)
        parent_ids = list({d.metadata["parent_id"] for d in child_docs})
        parents = self.docstore.mget(parent_ids)
        return [p for p in parents if p is not None]

class SimpleFileStore(BaseStore[str, any]):
    def __init__(self, path: str):
        self.path = path
        os.makedirs(path, exist_ok=True)

    def _get_fp(self, key: str) -> str:
        """Helper to create a safe file path from a key."""
        return os.path.join(self.path, key.replace("/", "_") + ".pkl")

    def mget(self, keys: Sequence[str]) -> list:
        results = []
        for key in keys:
            fp = self._get_fp(key)
            if os.path.exists(fp):
                with open(fp, "rb") as f:
                    results.append(pickle.load(f))
            else:
                results.append(None)
        return results

    def mset(self, kv_pairs: Sequence[tuple[str, any]]) -> None:
        for key, val in kv_pairs:
            fp = self._get_fp(key)
            with open(fp, "wb") as f:
                pickle.dump(val, f)

    def mdelete(self, keys: Sequence[str]) -> None:
        """Complete the deletion logic by removing the files from disk."""
        for key in keys:
            fp = self._get_fp(key)
            if os.path.exists(fp):
                os.remove(fp)

    def yield_keys(self, *, prefix: Optional[str] = None) -> Iterator[str]:
        """
        Required by BaseStore. 
        Iterates over the stored keys, optionally filtering by prefix.
        """
        for filename in os.listdir(self.path):
            if filename.endswith(".pkl"):
                # Restore the original key format by reversing the underscore replacement
                key = filename[:-4].replace("_", "/")
                if prefix is None or key.startswith(prefix):
                    yield key