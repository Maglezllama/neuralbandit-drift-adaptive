import numpy as np


class ContextualBanditEnvironment:
    def __init__(self, X, y, start_index=0):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y)

        self.n_samples = len(self.y)
        self.n_features = self.X.shape[1]

        self.actions = np.unique(self.y)
        self.n_actions = len(self.actions)

        self.start_index = start_index

    def get_index(self, t):
        return (self.start_index + t) % self.n_samples

    def get_context(self, t):
        index = self.get_index(t)
        return self.X[index]

    def get_reward(self, t, action):
        index = self.get_index(t)
        return int(action == self.y[index])