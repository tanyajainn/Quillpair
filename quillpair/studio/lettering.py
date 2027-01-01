"""Optional local text transcription. Only setup downloads model files."""
from pathlib import Path
import hashlib
import tempfile
from functools import lru_cache

ROOT = Path.home() / "QuillPairData" / "trocr-small-v1"
BASE = "https://huggingface.co/microsoft/trocr-small-handwritten/resolve/b4648cfa171985a6745f37ddd637e98c0da958ac/"
FILES = {
    "config.json":"2b6e06edec319984eca99c932d940bfa1f308db3f74d6279440b906c373bf727",
    "generation_config.json":"41149cdcffec4d657f32dfcddd9b208037f01286c9e07945c724908c58ed0193",
    "preprocessor_config.json":"eec0c686d2e2ea6d5887f87e1c6a34ef5bf1ba5b2ac98b8675e131da646fa1d2",
    "pytorch_model.bin":"1b83102cbc1520dee1c3937ac334da83da18cf4683d46ebd1bd4e93ebe584dd7",
    "sentencepiece.bpe.model":"6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4",
    "special_tokens_map.json":"58dc0a3d15e3bad4861bcf2dee770ea327344d185182d4c5d2bf253285e53a83",
    "tokenizer_config.json":"e098c98c6834fbcd3f3e75215e3e8b8868f0fe5bf07aef93d28e4f7196db293c",
}


def verified(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest() == expected


def install():
    import requests
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        target = ROOT / name
        if verified(target, digest):
            continue
        print("Downloading", name, flush=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            temp = Path(folder) / name
            with requests.get(BASE+name, stream=True, timeout=(12,120)) as r:
                r.raise_for_status()
                if not r.url.startswith("https://"):
                    raise ValueError("Unexpected transport.")
                with temp.open("wb") as dst:
                    for chunk in r.iter_content(1024*512):
                        dst.write(chunk)
                        if dst.tell() > 250_000_000:
                            raise ValueError("Excessive file size.")
            if not verified(temp, digest):
                raise ValueError("Model checksum mismatch.")
            temp.replace(target)


@lru_cache(maxsize=1)
def reader():
    if any(not verified(ROOT/name, digest) for name,digest in FILES.items()):
        raise ValueError("Run Setup-Lettering.cmd once, then restart Studio.")
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    model = VisionEncoderDecoderModel.from_pretrained(
        str(ROOT), local_files_only=True, weights_only=True, use_safetensors=False,
        trust_remote_code=False).eval()
    processor = TrOCRProcessor.from_pretrained(str(ROOT), local_files_only=True,
                                              use_fast=False, trust_remote_code=False)
    return model, processor


def transcribe(preview):
    from .engine import read_image
    model, processor = reader()
    import torch
    with torch.inference_mode():
        x = processor(images=read_image(preview),return_tensors="pt").pixel_values
        ids = model.generate(x, num_beams=5, num_return_sequences=5, max_new_tokens=22)
    terms = []
    for raw in processor.batch_decode(ids, skip_special_tokens=True):
        word = raw.strip(" .,-")
        if 2 <= len(word) <= 80 and all(c.isalpha() or c in " -'’" for c in word):
            if word.casefold() not in {w.casefold() for w in terms}:
                terms.append(word)
    return terms[:3]


if __name__ == "__main__":
    install()
    reader()
    print("Local lettering model ready.")
