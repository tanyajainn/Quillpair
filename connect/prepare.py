"""Create a fixed, synthetic snapshot. Never open a vault or serve a directory."""
from pathlib import Path
from itertools import combinations
import json, sys, io, base64, hashlib

here = Path(__file__).resolve().parent
studio = here.parent
checkpoint = Path.home() / "QuillPairData/v2/checkpoints/20261230_232937/best_model.pt"
digest = "1fe581271fb8684cd26a95f7f67a63528ac0e262741139385ac1e778feb6d4c8"


def build(root, weights, target):
    import numpy as np
    from PIL import Image, ImageDraw
    sys.path.insert(0,str(root))
    src = root / "quillpair/studio/demo.json"
    raw = src.read_bytes()
    if hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest() != digest:
        raise ValueError("Expected the original fictional samples from Studio 3.0.")
    from quillpair.studio.engine import Encoder
    enc = Encoder(weights)
    samples = [enc.extract(r["png"]) for r in json.loads(raw)["records"]]
    target.mkdir(exist_ok=True,parents=True)
    results = {}
    for i,j in combinations(range(len(samples)),2):
        key = f"{i+1}-{j+1}"
        a,b = samples[i],samples[j]
        score = float(np.clip(np.dot(a["vector"],b["vector"]),-1,1))
        canvas = Image.new("RGB",(560,166),"#ffffff")
        draw = ImageDraw.Draw(canvas)
        for pos,k in enumerate((i,j)):
            x = 16+pos*272
            draw.text((x,9),f"SAMPLE  0{k+1}",fill="#166150",font_size=14)
            with Image.open(io.BytesIO(base64.b64decode(samples[k]["preview"]))) as im:
                canvas.paste(im,(x,30))
        canvas.save(target/(key+".png"))
        results[key]=round(score,5)
    (target/"scores.json").write_text(json.dumps(results),encoding="utf8")
    markup=(here/"template.html").read_text(encoding="utf8")
    cards=[dict(pair=k,score=v,png=base64.b64encode((target/(k+".png")).read_bytes()).decode()) for k,v in results.items()]
    if weights is None:
        markup = markup.replace("QuillPair’s 4 × 8 spatial model","the shape baseline (no CNN)").replace("QuillPair’s model","the shape baseline")
    (target/"index.html").write_text(markup.replace("DEMO_DATA",json.dumps(cards)), encoding="utf8")
    print("Six fictional comparisons prepared. Open index.html in the output folder.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--baseline"]:
        build(studio,None,here/"baseline")
        raise SystemExit(0)
    if not studio.is_dir() or not checkpoint.is_file():
        raise SystemExit("Check the local V2 checkpoint.")
    build(studio,checkpoint,here/"demo")
