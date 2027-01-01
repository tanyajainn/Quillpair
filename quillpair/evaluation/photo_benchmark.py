"""Paired synthetic query correction. Enrollment always uses the standard path."""
import json
import cv2
import numpy as np
import torch
from training.demo_weights import images
from quillpair.studio.engine import Encoder
from quillpair.studio.spatial import embed
from quillpair.preprocessing.photo import photo_mask
from quillpair.preprocessing.denoise import adaptive_denoise
from .demo_benchmark import evaluate, open_set


def run(seed,angle):
    model = Encoder.demo()
    standard, corrected, extended, ext_corrected = [], [], [], []
    for group in images(seed,30,10):
        for i,gray in enumerate(group):
            if i<5:
                for arr in (standard, corrected, extended, ext_corrected):
                    arr.append(model.normalize(adaptive_denoise(gray)[0]))
                continue
            matrix = cv2.getRotationMatrix2D((260,110),angle if i%2 else -angle,1)
            matrix[:,2] += [20,60]
            for mode, raw, fix in [(cv2.BORDER_CONSTANT,standard,corrected),
                                    (cv2.BORDER_REPLICATE,extended,ext_corrected)]:
                image = cv2.warpAffine(gray,matrix,(560,340),borderMode=mode,borderValue=255)
                raw.append(model.normalize(adaptive_denoise(image)[0]))
                fix.append(photo_mask(image))
    def report(arr):
        with torch.inference_mode():
            x = torch.tensor(np.stack(arr),dtype=torch.float32).unsqueeze(1)/255
            z = torch.cat([embed(model.model.encoder,b) for b in x.split(16)]).numpy().reshape(30,10,-1)
        return {**evaluate(z[:20]),**open_set(z)}
    return dict(seed=seed,degrees=angle,white=report(standard),white_corrected=report(corrected),
                extended=report(extended),extended_corrected=report(ext_corrected))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for case in [(3402,10),(3519,8)]:
        print(json.dumps(run(*case)),flush=True)
