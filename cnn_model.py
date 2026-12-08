
import torch
import torch.nn as nn


class MalwareCNN(nn.Module):

    def __init__(self, input_features=2381, num_classes=57):

        super(MalwareCNN, self).__init__()

        self.network = nn.Sequential(

            # First convolution block
            nn.Conv1d(
                in_channels=1,
                out_channels=32,
                kernel_size=5,
                padding=2
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Second convolution block
            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Third convolution block
            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),

            # Classification layers
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# Select available device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


if __name__ == "__main__":

    model = MalwareCNN(
        input_features=2381,
        num_classes=57
    ).to(device)

    # Test with one sample
    sample = torch.randn(4, 1, 2381).to(device)

    output = model(sample)

    print("CNN model created successfully!")
    print("Training device:", device)
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Number of classes:", output.shape[1])
