from pydantic import BaseModel


class AblationConfig(BaseModel):
    variant_id: str
    label: str
    use_long_term_memory: bool = True
    use_openalex_metadata: bool = True
    use_fulltext: bool = True
    use_critic: bool = True


ABLATION_VARIANTS = {
    "full": AblationConfig(variant_id="full", label="完整系统"),
    "without_memory": AblationConfig(
        variant_id="without_memory",
        label="移除长期记忆",
        use_long_term_memory=False,
    ),
    "without_openalex_metadata": AblationConfig(
        variant_id="without_openalex_metadata",
        label="移除 OpenAlex 元数据补齐",
        use_openalex_metadata=False,
    ),
    "abstract_only": AblationConfig(
        variant_id="abstract_only",
        label="仅使用摘要，不获取全文",
        use_fulltext=False,
    ),
    "without_critic": AblationConfig(
        variant_id="without_critic",
        label="移除 Critic 校验",
        use_critic=False,
    ),
}


def get_ablation_config(variant_id: str | None) -> AblationConfig:
    return ABLATION_VARIANTS.get(str(variant_id or "full"), ABLATION_VARIANTS["full"])


def config_from_state(state: dict) -> AblationConfig:
    raw = state.get("ablation_config")
    if isinstance(raw, dict):
        return AblationConfig.model_validate(raw)
    return get_ablation_config(state.get("ablation_variant"))
