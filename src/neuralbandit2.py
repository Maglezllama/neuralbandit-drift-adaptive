
import numpy as np

from .neuralbandit1 import NeuralBandit1
from .exp3 import EXP3


class NeuralBandit2:
    def __init__(
        self,
        input_dim,
        actions,
        hidden_dims=(1, 5, 25, 50, 100),
        learning_rates=(0.01, 0.1, 1.0),
        gamma=0.005,
        gamma_model=0.1,
        seed=710
    ):
        self.actions = np.asarray(actions)
        self.n_actions = len(self.actions)

        # All combinations of hidden sizes and learning rates
        self.configurations = [
            (hidden_dim, learning_rate)
            for hidden_dim in hidden_dims
            for learning_rate in learning_rates
        ]

        self.n_models = len(self.configurations)

        # Initialize independent NeuralBandit1 models
        self.models = [
            NeuralBandit1(
                input_dim=input_dim,
                actions=self.actions,
                hidden_dim=hidden_dim,
                learning_rate=learning_rate,
                gamma=gamma,
                seed=seed + i
            )
            for i, (hidden_dim, learning_rate)
            in enumerate(self.configurations)
        ]

        # Initialize EXP3 for model selection
        self.exp3 = EXP3(
            n_models=self.n_models,
            gamma_model=gamma_model,
            seed=seed
        )

    def select_action(self, context):
        # Model probabilities before the action is selected
        model_probabilities = self.exp3.get_probabilities()

        # Action distributions from all NeuralBandit1 models
        action_probabilities = np.array([
            model.get_action_probabilities(context)[0]
            for model in self.models
        ])

        # Marginal action distribution under NeuralBandit2
        marginal_probabilities = (
            model_probabilities @ action_probabilities
        )

        # EXP3 selects one model
        model_idx, model_probability = (
            self.exp3.select_model()
        )

        # Selected model chooses an action
        action, _, _ = self.models[model_idx].select_action(
            context
        )

        action_idx = np.where(self.actions == action)[0][0]
        action_probability = float(
            marginal_probabilities[action_idx]
        )

        return (
            action,
            model_idx,
            model_probability,
            action_probability
        )

    def update(
        self,
        context,
        action,
        reward,
        model_idx,
        model_probability,
        action_probability
    ):
        # Update the network for the observed action
        # in every NeuralBandit1 model
        losses = [
            model.update(
                context=context,
                action=action,
                reward=reward,
                probability=action_probability
            )
            for model in self.models
        ]

        # Update EXP3 using the selected model's reward
        self.exp3.update(
            model_idx=model_idx,
            reward=reward,
            probability=model_probability
        )

        return losses
