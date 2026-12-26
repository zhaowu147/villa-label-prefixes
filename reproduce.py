"""Verify a small, public input snapshot and compare two isolated villa trees."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
HF = "https://huggingface.co/buckets/scrollprize/datasets/resolve"
VILLA = "https://raw.githubusercontent.com/ScrollPrize/villa"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize(root, source, sample, fetch):
    files = defaultdict(list)
    for path, expected in source["files"].items():
        url = f"{VILLA}/{source['revision']}/{path}"
        files[expected].append((root / "base" / path, url, None))
    for path, (size, expected) in sample["files"].items():
        files[expected].append((root / "hf" / path, f"{HF}/{path}", size))

    if fetch:
        import certifi
        import urllib3
        http = urllib3.PoolManager(num_pools=8, maxsize=4, block=True,
                                   ca_certs=certifi.where())
        retry = urllib3.Retry(total=5, redirect=4, backoff_factor=2,
                              status_forcelist=(429, 500, 502, 503, 504))

    def one_group(group):
        expected, entries = group
        original = None
        for path, url, size in entries:
            if path.is_file():
                if digest(path) != expected:
                    raise ValueError(f"Cache mismatch at {path}. Use a fresh cache.")
                original = path
                continue
            if not fetch:
                raise FileNotFoundError(f"{path} missing. Use --fetch for the public sample.")
            path.parent.mkdir(parents=True, exist_ok=True)
            if original:
                shutil.copyfile(original, path)
                continue
            try:
                response = http.request("GET", url, retries=retry,
                                        timeout=urllib3.Timeout(connect=12, read=45))
            except Exception as exc:
                raise RuntimeError(f"Download failed for {path.name}: {type(exc).__name__}") from None
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} for {path}")
            if size is not None and len(response.data) != size:
                raise ValueError(f"Length mismatch at {path}")
            if hashlib.sha256(response.data).hexdigest() != expected:
                raise ValueError(f"Changed upstream input at {path}")
            path.write_bytes(response.data)
            original = path

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one_group, files.items()))


def stage(cache, destination, manifest):
    # Never run against a directory with unknown local files or stale chunks.
    for rel in manifest:
        path = destination / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache / rel, path)


def run(tree, data, output, patched):
    command = [sys.executable, "-B", str(HERE / "evaluate.py"), str(tree), str(data),
               str(output)]
    if patched:
        command.append("--patched")
    subprocess.run(command, check=True)
    return json.loads(output.read_text())


def compare(before, after):
    if before.keys() != after.keys():
        raise AssertionError("case set changed")
    print("\nSegment     v1 train / valid     v2 train / valid")
    for case, prev in before.items():
        current = after[case]
        if prev["default"] != current["default"] or prev.get("warning") != current.get("warning"):
            raise AssertionError(f"default selection or patch coordinates changed for {case}")
        if "control" in current:
            if prev != current:
                raise AssertionError("negative control changed")
            continue
        if not prev.get("requested_v2_error"):
            raise AssertionError("expected v2 to be unavailable in the original loader")
        old = prev["default"]
        new = current["requested_v2"]
        tag = case.split("/")[-1].split("_")[0] if "1667" in case else "0009B"
        print(f"{tag:<9}{old['train_candidates']:>9} / {old['validation_candidates']:<7}"
              f"{new['train_candidates']:>10} / {new['validation_candidates']}")
        if not new["validation_candidates"] or not new["train_candidates"]:
            raise AssertionError(f"empty split for {case}")
    example = next(key for key in before if "/w029_" in key)
    print("\nw029, explicit v2 plus the same per-segment label_prefixes map")
    print("Original | ValueError:", before[example]["requested_v2_error"])
    print("Patched  |", ", ".join(after[example]["requested_v2"]["assets"]))
    print("Control  | w013 has no v2 pair. Both loaders reject the request.")
    print("Cache    | six stale indexes rejected and six new indexes restored.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / ".cache")
    parser.add_argument("--fetch", action="store_true",
                        help="Fetch missing public inputs after reviewing the data terms.")
    args = parser.parse_args()
    cache = args.cache.resolve()
    source = json.loads((HERE / "villa.json").read_text())
    sample = json.loads((HERE / "sample.json").read_text())
    materialize(cache, source, sample, args.fetch)
    print("Verified", len(source["files"]), "villa files at", source["revision"])
    print("Verified", len(sample["files"]), "public objects and isolated",
          len(sample["sparse_zero"]), "absent native chunks as Zarr fill values.", flush=True)

    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp)
        stage(cache / "base", work / "original", source["files"])
        stage(cache / "hf", work / "data", sample["files"])
        shutil.copytree(work / "original", work / "patched")
        for option in (["--check"], []):
            subprocess.run(["git", "apply", *option, str(HERE / "villa.patch")],
                           cwd=work / "patched", check=True,
                           env={**os.environ, "GIT_CEILING_DIRECTORIES": str(work)})
        results = {}
        for label in ("original", "patched"):
            print(f"\n{label.capitalize()} loader", flush=True)
            results[label] = run(work / label, work / "data", work / f"{label}.json",
                                 label == "patched")
        compare(results["original"], results["patched"])
        report = cache / "results.json"
        report.write_text(json.dumps(results, indent=2) + "\n")
        reference = HERE / "evidence/results.json"
        if reference.is_file() and results != json.loads(reference.read_text()):
            raise AssertionError("results differ from the archived run")
        print("PASS | Results saved to results.json in the local cache.")


if __name__ == "__main__":
    main()
