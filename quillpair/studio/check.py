"""Verify local integration using only bundled synthetic data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .engine import Encoder
from .server import create_app
from .upgrade import CHECKPOINT


def check(path):
    engine = Encoder(path)
    image = json.loads(Path(__file__).with_name("demo.json").read_text())["records"][0]["png"]
    v = engine.extract(image)["vector"]
    if len(v) != 4224 or not np.isclose(np.linalg.norm(v), 1):
        raise RuntimeError("Unexpected spatial vector.")
    with TemporaryDirectory() as d:
        headers = {"Origin":"http://localhost", "X-QuillPair":"check"}
        def post(action, **args):
            result = client.post("/api/"+action, json=args, headers=headers)
            if result.status_code != 200:
                raise RuntimeError(f"Self-check failed at {action}")
            return result.json
        for n in range(2):
            client = create_app(Path(d), engine, "check", "localhost").test_client()
            state = post("unlock", password="fictional example")
            sample = post("scan", permission=True, image=image)
            if n == 0:
                post("new", rev=state["rev"], candidate=sample["id"], confirmed=True)
            else:
                if sample["decision"]["status"] != "repeat":
                    raise RuntimeError("Repeat check failed.")
            post("lock")
    print("PASS | 4224 features | temporary vault reopened | repeat recognized")


if __name__ == "__main__":
    check(CHECKPOINT)
