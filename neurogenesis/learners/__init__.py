"""Baseline learners and policies decoupled from environments and evaluators."""

from neurogenesis.learners.baselines import (
    LinearRateLearner,
    Policy,
    RandomPolicy,
    TabularQLearner,
    augment_observation_with_task,
    build_learner,
    count_learner_parameters,
    encode_task_onehot,
)
from neurogenesis.learners.exploration import (
    ExplorationStrategy,
    LearningProgressExplorationStrategy,
    PredictionErrorExplorationStrategy,
    RandomExplorationStrategy,
    RewardOnlyExplorationStrategy,
    build_exploration_strategy,
)
from neurogenesis.learners.lif import LIFCell, LIFConfig
from neurogenesis.learners.plasticity import (
    PairSTDP,
    RewardModulatedSTDP,
    build_plasticity_strategy,
    encode_rate_spikes,
)
from neurogenesis.learners.prediction import NextStatePredictor
from neurogenesis.learners.snn import SNNQLearner, SpikingForwardResult, SpikingPolicyNetwork

__all__ = [
    "ExplorationStrategy",
    "LIFCell",
    "LIFConfig",
    "LearningProgressExplorationStrategy",
    "LinearRateLearner",
    "NextStatePredictor",
    "PairSTDP",
    "Policy",
    "PredictionErrorExplorationStrategy",
    "RandomExplorationStrategy",
    "RandomPolicy",
    "RewardModulatedSTDP",
    "RewardOnlyExplorationStrategy",
    "SNNQLearner",
    "SpikingForwardResult",
    "SpikingPolicyNetwork",
    "TabularQLearner",
    "augment_observation_with_task",
    "build_exploration_strategy",
    "build_learner",
    "build_plasticity_strategy",
    "count_learner_parameters",
    "encode_rate_spikes",
    "encode_task_onehot",
]
