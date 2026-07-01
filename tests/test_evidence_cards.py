from app.literature.evidence_cards import (
    build_evidence_cards,
    build_evidence_state,
    build_section_evidence,
)


def _state() -> dict:
    return {
        "selected_papers": [
            {
                "paper_id": "paper_full",
                "title": "Grounded RAG Evaluation",
                "evidence_level": "full_text",
            }
        ],
        "evidence_levels": {"paper_full": "full_text"},
        "paper_notes": {
            "paper_full": {
                "paper_id": "paper_full",
                "research_problem": "evaluate retrieval augmented generation",
                "method": "benchmark comparison",
                "dataset": "RAGBench",
                "metrics": "faithfulness",
                "main_findings": "retrieval and generation should be evaluated together",
                "limitations": "the benchmark scope is limited",
            }
        },
        "parsed_papers": {
            "paper_full": (
                "We propose a benchmark comparison for RAG evaluation. "
                "Experiments use the RAGBench dataset and faithfulness metric. "
                "The results show retrieval and generation should be evaluated together. "
                "A limitation is the narrow benchmark scope and future work should add domains."
            )
        },
        "parsed_paper_pages": {
            "paper_full": [
                {
                    "page": 3,
                    "text": (
                        "We propose a benchmark comparison for RAG evaluation. "
                        "Experiments use the RAGBench dataset and faithfulness metric."
                    ),
                },
                {
                    "page": 8,
                    "text": (
                        "The results show retrieval and generation should be evaluated together. "
                        "A limitation is the narrow benchmark scope and future work should add domains."
                    ),
                },
            ]
        },
        "literature_matrix": [
            {
                "paper_id": "paper_full",
                "evidence_level": "full_text",
                "task": "RAG evaluation",
                "method": "benchmark comparison",
                "dataset": "RAGBench",
                "metrics": "faithfulness",
                "findings": "joint evaluation is needed",
                "limitations": "narrow benchmark scope",
            }
        ],
    }


def test_evidence_cards_keep_original_page_and_snippet():
    cards = build_evidence_cards(_state())

    assert cards
    assert {card["page"] for card in cards} <= {3, 8}
    assert all(card["paper_id"] == "paper_full" for card in cards)
    assert any("RAGBench" in card["snippet"] for card in cards)
    assert any(card["section"] == "研究不足" for card in cards)


def test_section_evidence_groups_cards_for_writer():
    state = _state()
    cards = build_evidence_cards(state)
    sections = build_section_evidence(state, cards)

    assert {section["section"] for section in sections} >= {"方法对比", "研究不足", "发展趋势"}
    method_section = next(section for section in sections if section["section"] == "方法对比")
    assert method_section["matrix_claims"]
    assert method_section["evidence_cards"]


def test_evidence_state_routes_to_writer():
    result = build_evidence_state(_state())

    assert result["current_step"] == "evidence_synthesis"
    assert result["next_node"] == "writer_agent"
    assert result["evidence_cards"]
    assert result["section_evidence"]


def test_abstract_only_card_uses_abstract_without_fake_page():
    state = {
        "selected_papers": [
            {
                "paper_id": "paper_abstract",
                "title": "Abstract Study",
                "abstract": "This study discusses future evaluation directions and limitations.",
            }
        ],
        "evidence_levels": {"paper_abstract": "abstract_only"},
        "paper_notes": {"paper_abstract": {"main_findings": "future evaluation directions"}},
    }

    cards = build_evidence_cards(state)

    assert cards
    assert all(card["page"] is None for card in cards)
    assert all(card["evidence_level"] == "abstract_only" for card in cards)
