import hashlib
import json

from app.memory.schemas import MemoryIndexRecord, MemoryReference


def build_index_records(
    preferences: list[tuple],
    read_papers: list[tuple],
    core_papers: list[tuple],
    templates: list[tuple],
    reports: list[tuple],
) -> list[MemoryIndexRecord]:
    records = [_preference_record(row) for row in preferences]
    records.extend(_paper_record("read_paper", row) for row in read_papers)
    records.extend(_paper_record("core_paper", row) for row in core_papers)
    records.extend(_template_record(row) for row in templates)
    records.extend(_report_record(row) for row in reports)
    return records


def build_references(
    preferences: list[tuple],
    read_papers: list[tuple],
    core_papers: list[tuple],
    templates: list[tuple],
    reports: list[tuple],
) -> list[MemoryReference]:
    references = [
        _reference("user_preference", row[0], row[0]) for row in preferences
    ]
    references.extend(
        _reference("read_paper", row[1], row[0]) for row in read_papers
    )
    references.extend(
        _reference("core_paper", row[1], row[0]) for row in core_papers
    )
    references.extend(
        _reference("survey_template", row[0], row[0]) for row in templates
    )
    references.extend(
        _reference("survey_report", row[0], row[0]) for row in reports
    )
    return references


def memory_vector_id(memory_type: str, topic: str, record_key: str) -> str:
    identity = f"{memory_type}|{topic.strip().lower()}|{record_key.strip().lower()}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return f"memory-{digest}"


def _preference_record(row: tuple) -> MemoryIndexRecord:
    topic, keywords_json, year_start, year_end, citation_style = row[:5]
    keywords = "、".join(json.loads(keywords_json)) or "未记录"
    document = (
        f"研究主题：{topic}\n常用检索关键词：{keywords}\n"
        f"偏好年份：{year_start or '不限'} 至 {year_end or '不限'}\n"
        f"引用格式：{citation_style}"
    )
    return _record("user_preference", topic, topic, document)


def _paper_record(memory_type: str, row: tuple) -> MemoryIndexRecord:
    paper_id, topic, title, doi, arxiv_id, authors_json, year, evidence_level = row[:8]
    authors = "、".join(json.loads(authors_json)) or "未记录"
    label = "已读论文" if memory_type == "read_paper" else "核心论文"
    document = (
        f"{label}\n研究主题：{topic}\n论文标题：{title}\n"
        f"作者：{authors}\n年份：{year or '未知'}\n"
        f"DOI：{doi or '无'}\narXiv：{arxiv_id or '无'}\n证据等级：{evidence_level}"
    )
    return _record(memory_type, topic, paper_id, document)


def _template_record(row: tuple) -> MemoryIndexRecord:
    topic, structure = row[:2]
    document = f"研究主题：{topic}\n用户偏好的综述结构：\n{structure}"
    return _record("survey_template", topic, topic, document)


def _report_record(row: tuple) -> MemoryIndexRecord:
    topic, report = row[:2]
    report_summary = report[:1500]
    document = f"研究主题：{topic}\n已完成综述报告：\n{report_summary}"
    return _record("survey_report", topic, topic, document)


def _record(
    memory_type: str,
    topic: str,
    record_key: str,
    document: str,
) -> MemoryIndexRecord:
    vector_id = memory_vector_id(memory_type, topic, record_key)
    return MemoryIndexRecord(
        vector_id=vector_id,
        document=document,
        metadata={
            "memory_type": memory_type,
            "topic": topic,
            "record_key": record_key,
        },
    )


def _reference(memory_type: str, topic: str, record_key: str) -> MemoryReference:
    return MemoryReference(
        vector_id=memory_vector_id(memory_type, topic, record_key),
        memory_type=memory_type,
        topic=topic,
        record_key=record_key,
    )
