"""Downloads SQuAD 2.0 (CC BY-SA 4.0): Wikipedia paragraphs with questions written by people.

Half the questions of the dev set look answerable but are not, which is what makes it good
for measuring made-up answers. https://rajpurkar.github.io/SQuAD-explorer/
"""

import hashlib
import json
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/eee5fdbf62f8613a7812b03419e6b29617b74fd1/dataset/"
SHA256 = {"dev-v2.0.json": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
          "train-v2.0.json": "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002"}
DATA = Path(__file__).with_name("data")


def articles(name: str) -> list[dict]:
    path = DATA / name
    if not path.exists():
        print("downloading", name, flush=True)
        with urllib.request.urlopen(URL + name, timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != SHA256[name]:
            raise SystemExit(f"{name} is not the expected file")
        DATA.mkdir(exist_ok=True)
        path.write_bytes(data)
    return json.loads(path.read_text(encoding="utf-8"))["data"]
