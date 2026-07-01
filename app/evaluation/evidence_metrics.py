from app.evaluation.schemas import MetricResult


def evaluate_evidence(state: dict) -> list[MetricResult]:
    selected = [
        paper for paper in state.get("selected_papers", []) if isinstance(paper, dict)
    ]
    eligible = [
        paper
        for paper in selected
        if _level(state, paper) != "metadata_only" and paper.get("paper_id")
    ]
    cards = [
        card for card in state.get("evidence_cards", []) if isinstance(card, dict)
    ]
    card_paper_ids = {str(card.get("paper_id")) for card in cards if card.get("paper_id")}
    covered = sum(1 for paper in eligible if str(paper.get("paper_id")) in card_paper_ids)

    traceable = sum(1 for card in cards if _is_traceable(card))
    fulltext = [paper for paper in selected if _level(state, paper) == "full_text"]
    parsed = state.get("parsed_papers", {})
    parsed_count = sum(
        1 for paper in fulltext if str(paper.get("paper_id")) in parsed
    )

    return [
        MetricResult(
            key="evidence_card_coverage",
            label="核心论文证据卡覆盖率",
            dimension="evidence",
            score=_ratio(covered, len(eligible)),
            weight=0.50,
            passed=bool(eligible) and covered == len(eligible),
            value=f"{covered}/{len(eligible)}",
            target="100%",
            numerator=covered,
            denominator=len(eligible),
        ),
        MetricResult(
            key="evidence_traceability",
            label="证据卡原文可追溯率",
            dimension="evidence",
            score=_ratio(traceable, len(cards)),
            weight=0.25,
            passed=bool(cards) and traceable == len(cards),
            value=f"{traceable}/{len(cards)}",
            target="100%",
            numerator=traceable,
            denominator=len(cards),
        ),
        MetricResult(
            key="fulltext_parse_success",
            label="全文论文解析成功率",
            dimension="evidence",
            score=100.0 if not fulltext else _ratio(parsed_count, len(fulltext)),
            weight=0.25,
            passed=not fulltext or parsed_count == len(fulltext),
            value=f"{parsed_count}/{len(fulltext)}",
            target="100%",
            numerator=parsed_count,
            denominator=len(fulltext),
            details=["本次没有全文级论文。"] if not fulltext else [],
        ),
    ]


def _level(state: dict, paper: dict) -> str:
    paper_id = str(paper.get("paper_id") or "")
    return str(
        state.get("evidence_levels", {}).get(
            paper_id,
            paper.get("evidence_level", "metadata_only"),
        )
    )


def _is_traceable(card: dict) -> bool:
    if not card.get("paper_id") or not str(card.get("snippet") or "").strip():
        return False
    if card.get("evidence_level") == "full_text":
        return card.get("page") not in {None, ""}
    return True


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(min(100.0, numerator / denominator * 100), 2)
