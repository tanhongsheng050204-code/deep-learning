"""Downloads the dataset from Zenodo into data/ and checks that it is complete."""
import hashlib
import urllib.request
from pathlib import Path

NAME = "annotated_bicodemix_publicsa_v2.csv"
URL = f"https://zenodo.org/api/records/11642494/files/{NAME}/content"
MD5 = "0a388753e8f8a08928f29d45ed46a129"

path = Path(__file__).resolve().parent / "data" / NAME
path.parent.mkdir(exist_ok=True)
if not path.exists():
    urllib.request.urlretrieve(URL, path)
if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
    raise SystemExit(f"{path} is incomplete. Delete it and run this again.")
print("Dataset ready:", path)
