"""Train only on generated curves. No network, vault or user dataset."""
from pathlib import Path
import argparse
import numpy as np
import torch
from training.build_synthetic import template, render
from quillpair.studio.engine import Encoder
from quillpair.models.siamese import SiameseNetwork
from quillpair.models.loss import ContrastiveLoss


def images(seed, families, count):
    rng = np.random.default_rng(seed)
    for _ in range(families):
        base = template(rng)
        yield [render(base,rng) for _ in range(count)]


def train(out):
    torch.manual_seed(3401)
    torch.set_num_threads(2)
    model = SiameseNetwork()
    loss_fn = ContrastiveLoss()
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    enc = Encoder()
    from quillpair.preprocessing.denoise import adaptive_denoise
    pixels = [enc.normalize(adaptive_denoise(im)[0]) for group in images(3401,48,6) for im in group]
    x = torch.tensor(np.stack(pixels),dtype=torch.float32).unsqueeze(1)/255
    y = torch.arange(48).repeat_interleave(6)
    model.train()
    for epoch in range(7):
        losses=[]
        for idx in torch.randperm(len(y)).split(24):
            # Embed each image once, then pair it with all other images in this batch.
            z=model.encoder(x[idx])
            a,b=torch.triu_indices(len(idx),len(idx),offset=1)
            same=(y[idx[a]]==y[idx[b]])
            if not same.any():
                continue
            pos=torch.where(same)[0]
            neg=torch.where(~same)[0]
            pairs=torch.cat((pos,neg[torch.randperm(len(neg))[:len(pos)]]))
            loss=loss_fn(z[a[pairs]],z[b[pairs]],same[pairs].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(epoch+1, float(np.mean(losses)), flush=True)
    with out.open('xb') as f:
        np.savez_compressed(f,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    train(parser.parse_args().output)
