"""Add a Generator subclass here to expose it to training, evaluation and search."""

from .base import Condition, Generator
from .bridge import GaussianBridge
from .flow_matching import LambdaFlow
from .gvrnn import GraphVRNN
from .transformer import TrajectoryTransformer

GENERATORS = {
    "flow_matching": LambdaFlow,
    "transformer": TrajectoryTransformer,
    "gvrnn": GraphVRNN,
    "bridge": GaussianBridge,
}

__all__ = ["Condition", "Generator", "GENERATORS"]
