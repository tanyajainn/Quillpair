import torch
import torch.nn as nn


class ContrastiveLoss(nn.Module):
    """Contrastive loss with 1=same and 0=different."""

    def __init__(self, margin=1.0):
        super().__init__()

        if not 0 < margin <= 2:
            raise ValueError("Margin must be in (0, 2].")

        self.margin = margin

    def forward(self, embedding_a, embedding_b, labels):

        distance = torch.linalg.vector_norm(
            embedding_a - embedding_b,
            dim=1
        )

        positive_loss = labels * distance.pow(2)

        negative_loss = (1 - labels) * torch.clamp(
            self.margin - distance,
            min=0
        ).pow(2)

        return (positive_loss + negative_loss).mean()
