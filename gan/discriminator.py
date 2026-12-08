
import torch
import torch.nn as nn


class MalwareDiscriminator(nn.Module):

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

        self.network = nn.Sequential(

            nn.Linear(input_dim + embedding_dim, 2048),
            nn.LeakyReLU(0.2),

            nn.Linear(2048, 1024),
            nn.LeakyReLU(0.2),

            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, 1)
        )

    def forward(self, features, labels):

        label_features = self.label_embedding(labels)

        combined = torch.cat(
            [features, label_features],
            dim=1
        )

        return self.network(combined).squeeze(1)
