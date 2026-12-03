import argparse
from .index import ingest, read
from .models import download

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["ingest", "inspect", "rebuild", "download"])
parser.add_argument("--dense", action="store_true", default=None)
args = parser.parse_args()
if args.command == "download":
    download()
elif args.command == "inspect":
    snapshot, chunks, v = read()
    print(snapshot, len(chunks), "clauses, dense:", v is not None)
    for c in chunks:
        print(c["id"], c["effective_from"], c["effective_to"], c["source"])
else:
    print(ingest(dense=args.dense, force=args.command == "rebuild"))
