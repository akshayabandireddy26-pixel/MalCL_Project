import torch
import torch.nn as nn


class MalwareDiscriminatorV2(nn.Module):

    def __init__(
        self,
        input_dim=2381,
        num_classes=57,
        embedding_dim=32
    ):
        super().__init__()

        self.label_embedding = nn.Embedding(
            num_classes,
            embedding_dim
        )

        self.layer1 = nn.Linear(
            input_dim + embedding_dim, 2048
        )

        self.layer2 = nn.Linear(2048, 1024)

        self.layer3 = nn.Linear(1024, 512)

        self.output_layer = nn.Linear(512, 1)

        self.activation = nn.LeakyReLU(0.2)

    def forward_with_features(self, features, labels):

        label_features = self.label_embedding(labels)

        combined = torch.cat(
            [features, label_features],
            dim=1
        )

        x = self.activation(self.layer1(combined))
        x = self.activation(self.layer2(x))
        hidden_features = self.activation(self.layer3(x))

        scores = self.output_layer(
            hidden_features
        ).squeeze(1)

        return scores, hidden_features

    def forward(self, features, labels):

        scores, _ = self.forward_with_features(
            features, labels
        )

        return scores
