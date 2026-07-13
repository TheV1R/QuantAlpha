"""QuantAlpha integrated research pipelines."""

from quantalpha.pipeline.config import (
    FactorPipelineConfig,
)
from quantalpha.pipeline.factor_pipeline import (
    FactorPipeline,
)


__all__ = [
    "FactorPipeline",
    "FactorPipelineConfig",
]