import re

from app.evaluation.schemas import BenchmarkCase, GateResult, MetricResult


def evaluate_retrieval(
    state: dict,
    benchmark_case: BenchmarkCase | None = None,
) -> tuple[list[MetricResult], list[GateResult]]:
    candidates = [
        paper
        for paper in state.get("paper_candidates", [])
        if isinstance(paper, dict)
    ]
    remote_candidates = [
        paper for paper in candidates if paper.get("source") != "local_pdf"
    ]
    zotero_enabled = bool(state.get("use_zotero_mcp"))
    allowed_sources = {"arxiv", "zotero"} if zotero_enabled else {"arxiv"}
    arxiv_count = sum(
        1 for paper in remote_candidates if paper.get("source") == "arxiv"
    )
    zotero_count = sum(
        1 for paper in remote_candidates if paper.get("source") == "zotero"
    )
    compliant_count = sum(
        1 for paper in remote_candidates if paper.get("source") in allowed_sources
    )
    source_passed = bool(candidates) and compliant_count == len(remote_candidates)
    source_score = (
        100.0
        if candidates and not remote_candidates
        else _ratio(compliant_count, len(remote_candidates))
    )

    unique_keys = {_paper_key(paper) for paper in candidates if _paper_key(paper)}
    dedup_score = _ratio(len(unique_keys), len(candidates))

    selected = [
        paper for paper in state.get("selected_papers", []) if isinstance(paper, dict)
    ]
    minimum = benchmark_case.min_selected_papers if benchmark_case else 1
    selection_score = 100.0 if len(selected) >= minimum else _ratio(len(selected), minimum)

    metrics = [
        MetricResult(
            key="arxiv_source_compliance",
            label="候选论文来源合规率",
            dimension="retrieval",
            score=source_score,
            weight=0.45,
            passed=source_passed,
            value=f"{compliant_count}/{len(remote_candidates)}",
            target="100%",
            numerator=compliant_count,
            denominator=len(remote_candidates),
        ),
        MetricResult(
            key="candidate_uniqueness",
            label="候选论文去重率",
            dimension="retrieval",
            score=dedup_score,
            weight=0.25,
            passed=bool(candidates) and len(unique_keys) == len(candidates),
            value=f"{len(unique_keys)}/{len(candidates)}",
            target="100%",
            numerator=len(unique_keys),
            denominator=len(candidates),
        ),
        MetricResult(
            key="selected_paper_count",
            label="核心论文数量达标",
            dimension="retrieval",
            score=selection_score,
            weight=0.30,
            passed=len(selected) >= minimum,
            value=len(selected),
            target=f">={minimum}",
        ),
    ]

    if benchmark_case and benchmark_case.expected_keywords:
        metrics.append(_keyword_coverage(selected, benchmark_case.expected_keywords))

    tool_names = {
        str(item.get("tool_name") or "")
        for item in state.get("tool_outputs", [])
        if isinstance(item, dict)
    }
    has_openalex_candidate = any(
        paper.get("source") == "openalex" for paper in remote_candidates
    )
    openalex_search_used = "openalex_search_tool" in tool_names
    invalid_unpaywall_tools = sorted(
        name
        for name in tool_names
        if "unpaywall" in name and name != "unpaywall_access_tool"
    )
    gates = [
        GateResult(
            key="candidate_source_contract",
            label=(
                "候选论文只能来自 Zotero 或 arXiv"
                if zotero_enabled
                else "候选论文只能来自 arXiv"
            ),
            passed=source_passed,
            reason=(
                (
                    f"候选来源合规：Zotero {zotero_count} 篇，arXiv {arxiv_count} 篇；"
                    "本地上传 PDF 不参与来源判定。"
                    if zotero_enabled
                    else "全部远程候选均来自 arXiv；本地上传 PDF 不参与来源判定。"
                )
                if source_passed
                else "检测到当前模式不允许的候选来源，或候选论文为空。"
            ),
        ),
        GateResult(
            key="openalex_metadata_only",
            label="OpenAlex 仅用于元数据补齐",
            passed=not has_openalex_candidate and not openalex_search_used,
            reason=(
                "未发现 OpenAlex 候选检索。"
                if not has_openalex_candidate and not openalex_search_used
                else "检测到 OpenAlex 候选或 openalex_search_tool 调用。"
            ),
        ),
        GateResult(
            key="unpaywall_access_only",
            label="Unpaywall 仅用于权限判断",
            passed=not invalid_unpaywall_tools,
            reason=(
                "Unpaywall 调用均为权限检查。"
                if not invalid_unpaywall_tools
                else f"检测到越权工具：{', '.join(invalid_unpaywall_tools)}"
            ),
        ),
    ]
    return metrics, gates


def _keyword_coverage(papers: list[dict], keywords: list[str]) -> MetricResult:
    corpus = " ".join(
        f"{paper.get('title', '')} {paper.get('abstract', '')}" for paper in papers
    ).lower()
    matched = [keyword for keyword in keywords if keyword.lower() in corpus]
    score = _ratio(len(matched), len(keywords))
    return MetricResult(
        key="benchmark_keyword_coverage",
        label="Benchmark 关键词覆盖率",
        dimension="retrieval",
        score=score,
        weight=0.20,
        passed=score >= 60,
        value=f"{len(matched)}/{len(keywords)}",
        target=">=60%",
        numerator=len(matched),
        denominator=len(keywords),
        details=[f"已覆盖：{', '.join(matched)}"] if matched else [],
    )


def _paper_key(paper: dict) -> str:
    value = paper.get("paper_id") or paper.get("doi") or paper.get("title") or ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(min(100.0, numerator / denominator * 100), 2)
