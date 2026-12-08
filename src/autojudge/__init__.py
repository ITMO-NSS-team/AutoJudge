"""Public AutoJudge API, loaded on demand without creating agents on import."""

from importlib import import_module

from dotenv import load_dotenv

load_dotenv()

_EXPORTS = {
    "autojudge": (".main", "autojudge"),
    "Pipeline": (".pipeline", "Pipeline"),
    "PipelineBuilder": (".pipeline", "PipelineBuilder"),
    "AgentNode": (".pipeline", "AgentNode"),
    "AgentPool": (".agent_pool", "AgentPool"),
    "DefaultAgents": (".agent_pool", "DefaultAgents"),
    "RESEARCH_POOL": (".agent_pool", "RESEARCH_POOL"),
    "PLANNING_POOL": (".agent_pool", "PLANNING_POOL"),
    "ALL_AGENTS_POOL": (".agent_pool", "ALL_AGENTS_POOL"),
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
