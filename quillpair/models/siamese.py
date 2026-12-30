import torch
import torch.nn as nn
import torch.nn.functional as F


class SignatureEncoder(nn.Module):
    """Learn a numerical representation of a signature."""

    def __init__(self, embedding_dim=128):
        super().__init__()

        self.features = nn.Sequential(
            self.conv_block(1, 16),
            self.conv_block(16, 32),
            self.conv_block(32, 64),
            self.conv_block(64, 128)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.embedding = nn.Linear(
            128,
            embedding_dim
        )

    @staticmethod
    def conv_block(in_channels, out_channels):

        return nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2)
        )

    def forward(self, x):

        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(
                "Expected input shape [B, 1, H, W]"
            )

        x = self.features(x)

        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = self.embedding(x)

        return F.normalize(x, p=2, dim=1)


class SiameseNetwork(nn.Module):
    """Compare signatures using a shared encoder."""

    def __init__(self, embedding_dim=128):
        super().__init__()

        self.encoder = SignatureEncoder(
            embedding_dim
        )

    def forward(self, image_a, image_b):

        if image_a.shape != image_b.shape:
            raise ValueError("Input shapes must match.")

        combined = torch.cat(
            [image_a, image_b],
            dim=0
        )

        embeddings = self.encoder(combined)

        embedding_a, embedding_b = embeddings.chunk(
            2,
            dim=0
        )

        return embedding_a, embedding_b

    def similarity(self, embedding_a, embedding_b):

        return F.cosine_similarity(
            embedding_a,
            embedding_b,
            dim=1
        )
