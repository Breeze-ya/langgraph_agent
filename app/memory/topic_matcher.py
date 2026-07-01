"""历史研究主题的独立语义匹配。"""

import math
from collections.abc import Callable


def match_research_topics(
    query: str,
    topics: list[str],
    embedding_function: Callable,
    *,
    top_k: int = 3,
    max_distance: float = 0.45,
) -> list[tuple[str, float]]:
    """只比较主题文本，避免论文标题或报告正文触发历史研究。"""
    unique_topics = list(dict.fromkeys(topic.strip() for topic in topics if topic.strip()))
    if not query.strip() or not unique_topics:
        return []

    vectors = embedding_function([query.strip(), *unique_topics])
    if len(vectors) != len(unique_topics) + 1:
        return []

    query_vector = vectors[0]
    matches = []
    for topic, vector in zip(unique_topics, vectors[1:]):
        distance = cosine_distance(query_vector, vector)
        if distance <= max_distance:
            matches.append((topic, distance))
    matches.sort(key=lambda item: item[1])
    return matches[: max(1, top_k)]


def cosine_distance(left: list[float], right: list[float]) -> float:
    if len(left) == 0 or len(left) != len(right):
        return 1.0
    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 1.0
    return 1.0 - dot_product / (left_norm * right_norm)
