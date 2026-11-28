"""Fetch and verify pinned official TSLib source into ignored third_party/."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rememtree.baselines import fetch_tslib, DEFAULT_TSLIB_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_TSLIB_ROOT)
    args = parser.parse_args()
    manifest = fetch_tslib(args.root)
    print(json.dumps({"root": str(args.root.resolve()), "commit": manifest["commit"],
                      "archive_sha256": manifest["archive_sha256"], "models": manifest["models"],
                      "verified_source_files": len(manifest["source_file_sha256"])}, indent=2))
    print("For PatchTST / iTransformer, install the upstream import dependency:")
    print("  python -m pip install reformer-pytorch==1.4.4")
    print("Source remains unmodified; TSMixer is the implementation in TSLib, not its original author repository.")


if __name__ == "__main__":
    main()
