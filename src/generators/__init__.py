"""Add a Generator subclass here to expose it to training, evaluation and search."""

from .base import Condition, Generator
from .bridge import GaussianBridge
from .flow_matching import EventFlow, LambdaFlow
from .gvrnn import GraphVRNN
from .transformer import EventTransformer, TrajectoryTransformer

GENERATORS = {
    "flow_matching": LambdaFlow,
    "transformer": TrajectoryTransformer,
    "gvrnn": GraphVRNN,
    "bridge": GaussianBridge,
}

EVENT_MODELS = {"event_transformer": EventTransformer, "event_flow": EventFlow}
ALL_MODELS = {**GENERATORS, **EVENT_MODELS}

__all__ = ["Condition", "Generator", "GENERATORS", "EVENT_MODELS", "ALL_MODELS"]
