import numpy as np
import torch
import torch.nn as nn


class RewardNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Sigmoid(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


def initialize_network(network):
    for module in network.modules():
        if isinstance(module, nn.Linear):
            nn.init.uniform_(
                module.weight,
                a=-0.5,
                b=0.5
            )
            nn.init.zeros_(module.bias)


class NeuralBandit1:
    def __init__(
        self,
        input_dim,
        actions,
        hidden_dim=5,
        learning_rate=0.01,
        gamma=0.005,
        seed=710
    ):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        self.input_dim = input_dim
        self.actions = np.asarray(actions)
        self.n_actions = len(self.actions)
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.gamma = gamma

        self.networks = nn.ModuleDict({
            str(action): RewardNetwork(
                input_dim=input_dim,
                hidden_dim=hidden_dim
            )
            for action in self.actions
        })

        for network in self.networks.values():
            initialize_network(network)

    
    def get_action_probabilities(self, context):
        x = torch.as_tensor(context, dtype=torch.float32)

        with torch.no_grad():
            predicted_rewards = np.array([
                self.networks[str(action)](x).item()
                for action in self.actions
            ])

        greedy_index = np.argmax(predicted_rewards)

        probabilities = np.full(
            self.n_actions,
            self.gamma / self.n_actions
        )
        probabilities[greedy_index] += 1 - self.gamma

        return probabilities, predicted_rewards


    
    def select_action(self, context):
        probabilities, predicted_rewards = (
            self.get_action_probabilities(context)
        )

        selected_index = self.rng.choice(
            self.n_actions,
            p=probabilities
        )

        selected_action = self.actions[selected_index]
        selection_probability = probabilities[selected_index]

        return selected_action, selection_probability, predicted_rewards


    def update(self, context, action, reward, probability):
        network = self.networks[str(action)]

        x = torch.as_tensor(context, dtype=torch.float32)
        reward_tensor = torch.tensor(
            [reward],
            dtype=torch.float32
        )

        predicted_reward = network(x)

        loss = (
            0.5
            * (predicted_reward - reward_tensor).pow(2).mean()
            / probability
        )

        network.zero_grad()
        loss.backward()

        with torch.no_grad():
            for parameter in network.parameters():
                parameter -= (
                    self.learning_rate * parameter.grad
                )

        return loss.item()