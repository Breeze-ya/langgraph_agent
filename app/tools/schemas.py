from typing import Literal, Optional

from pydantic import BaseModel, Field


EvidenceLevel = Literal["full_text", "abstract_only", "metadata_only"]


class Paper(BaseModel):
    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    abstract: Optional[str] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    source: str
    url: Optional[str] = None
    pdf_url: Optional[str] = None
    pdf_urls: list[str] = Field(default_factory=list)
    zotero_item_key: Optional[str] = None
    citation_key: Optional[str] = None
    local_library: bool = False
    citation_count: int = 0
    relevance_score: float = 0.0
    fulltext_available: bool = False
    evidence_level: EvidenceLevel = "metadata_only"


class ToolResult(BaseModel):
    tool_name: str
    status: Literal["success", "failed"]
    result: list | dict
    error: Optional[str] = None
    metadata: dict = Field(default_factory=dict)


class QueryPlan(BaseModel):
    search_plan: list[str] = Field(min_length=1)
    search_queries: list[str] = Field(min_length=3, max_length=8)
