"""Meta-agent implementations, imported only when requested."""

from importlib import import_module

_EXPORTS = {
    "PoolGenerator": (".pool_gen", "PoolGenerator"),
    "PoolGenerator_WW": (".pool_gen_ww", "PoolGenerator_WW"),
    "GraphGenerator": (".graph_gen", "GraphGenerator"),
    "TraceSummarizer": (".summary_agent", "TraceSummarizer"),
    "StepByStepSummarizer": (
        ".step_by_step_summarizer",
        "StepByStepSummarizer",
    ),
    "StepsBatchSummarizer": (
        ".steps_batch_summarizer",
        "StepsBatchSummarizer",
    ),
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
