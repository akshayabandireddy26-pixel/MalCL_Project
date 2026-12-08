
import torch
import torch.nn as nn


class MalwareGenerator(nn.Module):

    def __init__(
        self,
        latent_dim=128,
        num_classes=57,
        output_dim=2381,
        embedding_dim=32
    ):
        super().__init__()

        self.latent_dim = latent_dim

        self.label_embedding = nn.Embedding(
            num_classes,
            embedding_dim
        )

        self.network = nn.Sequential(

            nn.Linear(latent_dim + embedding_dim, 512),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(512),

            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(1024),

            nn.Linear(1024, 2048),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(2048),

            nn.Linear(2048, output_dim)
        )

    def forward(self, noise, labels):

        label_features = self.label_embedding(labels)

        combined = torch.cat(
            [noise, label_features],
            dim=1
        )

        generated_features = self.network(combined)

        return generated_features
