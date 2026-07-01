def review_required(review_type: str) -> bool:
    return review_type in {
        "memory_reuse",
        "selected_papers",
        "fulltext_required",
        "long_term_memory",
        "config_required",
    }
