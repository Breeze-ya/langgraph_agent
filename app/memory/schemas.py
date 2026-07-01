from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class UserPreferenceMemory(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topic: str = Field(min_length=1)
    keywords: list[str] = Field(default_factory=list)
    year_start: int | None = None
    year_end: int | None = None
    citation_style: str = "gbt7714"


class PaperMemory(BaseModel):
    model_config = ConfigDict(extra="ignore")

    paper_id: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    title: str = Field(min_length=1)
    doi: str | None = None
    arxiv_id: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    evidence_level: str = "metadata_only"


class SurveyTemplateMemory(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topic: str = Field(min_length=1)
    structure: str = Field(min_length=1)


class SurveyReportMemory(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topic: str = Field(min_length=1)
    report: str = Field(min_length=1)


class LongTermMemoryCandidate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    memory_type: Literal[
        "user_preference",
        "read_paper",
        "core_paper",
        "survey_template",
        "survey_report",
    ]
    payload: dict


class MemoryReference(BaseModel):
    model_config = ConfigDict(extra="ignore")

    vector_id: str
    memory_type: str
    topic: str
    record_key: str
    distance: float | None = None


class MemoryIndexRecord(BaseModel):
    vector_id: str
    document: str
    metadata: dict[str, str | int | float | bool]


class MemorySaveResult(BaseModel):
    sqlite_saved_count: int = 0
    chroma_indexed_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class MemorySearchResult(BaseModel):
    context: str = ""
    matched_count: int = 0
    semantic_match_count: int = 0
    matched_research: list[dict] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
