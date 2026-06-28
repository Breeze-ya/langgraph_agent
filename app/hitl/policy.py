def review_required(review_type: str) -> bool:
    return review_type in {
        "selected_papers",
        "literature_matrix",
        "draft_outline",
        "final_report",
        "config_required",
    }
