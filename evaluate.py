"""Run the pinned villa loader, patch finder and cache against real Zarr subsets."""

import argparse
import ast
import hashlib
import json
import pickle
from pathlib import Path
import sys
import tempfile
import warnings

import numpy as np
import zarr


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def import_villa(tree):
    # Only the required source modules are present. The outer package, whose
    # __init__ loads optional dependencies, is a namespace package here.
    src = tree / "vesuvius/src"
    sys.path.insert(0, str(src))
    from vesuvius.ink_detection import config
    from vesuvius.ink_detection.data import patch_cache, patch_finding_default, segment

    for module in (config, patch_cache, patch_finding_default, segment):
        check(Path(module.__file__).resolve().is_relative_to(src), "wrong villa tree")

    # Extract only the pure NumPy helper. The rest of this file imports native
    # VC transforms for image normalization, which this experiment never calls.
    path = Path(segment.__file__).with_name("normalization.py")
    fn = next(node for node in ast.parse(path.read_text()).body
              if isinstance(node, ast.FunctionDef) and node.name == "exclude_validation_voxels")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return (config.InkDataConfig, segment.gather_segments,
            patch_finding_default.find_segment_patches, patch_cache,
            namespace["exclude_validation_voxels"])


def open_array(path, scale):
    return zarr.open_array(str(Path(path) / str(scale)), mode="r")


def plane(path, scale=5, row=None, col=None):
    arr = open_array(path, scale)
    mid = arr.shape[0] // 2
    if row is None:
        return arr[mid]
    check(arr.chunks == (65, 128, 128), "unexpected native chunk shape")
    return arr[mid, row * 128:(row + 1) * 128, col * 128:(col + 1) * 128]


def settings(folder, version=None, prefixes=None):
    name = folder.name
    dataset = {
        "segments_path": str(folder.parent),
        "segments": [name],
        "surface_volume_path": str(folder / (name + ".zarr")),
        "volume_scale": 0,
    }
    if prefixes is not None:
        dataset["label_prefixes"] = prefixes
    return {
        "mode": "flat", "patch_size": [17, 256, 256],
        "patch_overlap": 0.5, "patch_finding_scale": 5,
        "patch_min_labeled_coverage": 0.02,
        "image_normalization": "none", "datasets": [dataset],
        "label_version": version,
    }


def expect_error(func, exc, text):
    try:
        func()
    except exc as error:
        check(text in str(error), f"unexpected {type(error).__name__}: {error}")
        return str(error)
    raise AssertionError(f"expected {exc.__name__} containing {text!r}")


def resolve(folder, version=None, prefixes=None):
    cfg = InkDataConfig.from_mapping(settings(folder, version, prefixes))
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        selected, = gather_segments(cfg)
    return selected, [str(w.message).replace(str(folder.parent), "ink/" + folder.parent.name)
                      for w in notices]


def count(array):
    return int(np.count_nonzero(array))


def digest(patches):
    rows = [(p.bbox, p.is_validation) for p in patches]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def sample(segment):
    train, valid = find_segment_patches(segment, open_array)
    patches = train + valid
    check(all(p.supervision_mask == segment.validation_mask for p in valid),
          "validation did not use its own mask")
    return {
        "assets": [p.name if p else None for p in (
            segment.inklabels, segment.supervision_mask, segment.validation_mask)],
        "train_candidates": len(train),
        "validation_candidates": len(valid),
        "candidate_digest": digest(patches),
    }, patches


def probe_positions(old, new, val):
    # Fixed stratified spot checks. These are not random accuracy samples.
    def choose(mask):
        points = np.argwhere(mask)
        median = np.median(points, axis=0)
        y, x = points[np.argmin(np.sum((points - median) ** 2, axis=1))]
        return [int(y * 32 + 16) // 128, int(x * 32 + 16) // 128]
    return {"legacy": choose(old), "v2_train_only": choose(new & ~val & ~old)}


def compare_masks(old, new, scale, row=None, col=None):
    def read(path):
        return plane(path, scale, row, col)
    previous, supervision, val = map(
        read, (old.supervision_mask, new.supervision_mask, new.validation_mask))
    ink_before, ink_after = read(old.inklabels), read(new.inklabels)
    check(previous.shape == supervision.shape == val.shape == ink_before.shape
          == ink_after.shape, "incompatible mask dimensions")
    train = exclude_validation_voxels(supervision, val)
    check(np.array_equal(train > 0, (supervision > 0) & (val == 0)), "split mismatch")
    result = {
        "v1_supervision": count(previous),
        "v2_supervision": count(supervision),
        "v2_validation": count(val),
        "v2_validation_outside_supervision": count((val > 0) & (supervision == 0)),
        "v1_inside_v2_validation": count((previous > 0) & (val > 0)),
        "v2_train": count(train),
        "v2_train_inside_v2_validation": count((train > 0) & (val > 0)),
        "v1_ink_in_train": count((ink_before > 0) & (previous > 0)),
        "v2_ink_in_train": count((ink_after > 0) & (train > 0)),
    }
    if scale == 0:
        image = read(new.image_volume)
        check(image.shape == (128, 128) == val.shape, "native window mismatch")
        result.update(chunk_yx=[row, col], nonzero_image_pixels=count(image))
    else:
        result["shape_yx"] = list(val.shape)
        result["probe_chunks"] = probe_positions(previous > 0, supervision > 0, val > 0)
    return result


def cache_check(old_patches, new_patches):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "patches.json"
        seg = new_patches[0].segment
        def load():
            return patch_cache.load_patch_cache(path, config=seg.data_config, segments=[seg])
        patch_cache.save_patch_cache(path, old_patches)
        check(load() is None, "reused an old split")
        patch_cache.save_patch_cache(path, new_patches)
        restored = load()
        check(restored is not None and digest(restored) == digest(new_patches),
              "new cache did not round-trip")
        check([str(p.supervision_mask) for p in restored] ==
              [str(p.supervision_mask) for p in new_patches], "wrong active mask after reload")


def evaluate(folder, patched):
    name = folder.name
    prefix = name.removesuffix("_2um")
    mapping = {name: prefix}
    old, notices = resolve(folder)
    check(old.validation_mask is None and old.inklabels.name == name + "_inklabels.zarr",
          "unexpected legacy selection")
    pinned, _ = resolve(folder, "v1")
    check(pinned.cache_key == old.cache_key, "explicit v1 differs from default")
    missing = "does not contain matching .zarr labels for version v2"
    expect_error(lambda: resolve(folder, "v2"), ValueError, missing)
    if name.startswith("w013_"):
        expect_error(lambda: resolve(folder, "v2", mapping), ValueError, missing)
        return {"control": "no v2, still rejected", "default": old.inklabels.name}
    check(len(notices) == 1 and "no validation mask selected" in notices[0],
          "expected original warning")
    baseline, original_patches = sample(old)
    result = {"default": baseline, "warning": notices[0]}
    if not patched:
        error = expect_error(lambda: resolve(folder, "v2", mapping), ValueError, missing)
        result["requested_v2_error"] = error.replace(str(folder.parent), "ink/" + folder.parent.name)
        return result

    current, warnings_v2 = resolve(folder, "v2", mapping)
    check(not warnings_v2, "unexpected v2 warning")
    check(current.image_volume == old.image_volume, "image path changed")
    check(pickle.loads(pickle.dumps(current.source)) == current.source, "worker pickle failed")
    for kind in ("inklabels", "supervision_mask", "validation_mask"):
        asset = getattr(current, kind)
        check(asset == folder / f"{prefix}_{kind}_v2.zarr", f"wrong {kind} selection")
        for scale in (0, 5):
            check(open_array(asset, scale).shape[1:] == open_array(current.image_volume, scale).shape[1:],
                  "image/label canvas mismatch")

    automatic, _ = resolve(folder, None, mapping)
    check(automatic.cache_key == current.cache_key, "highest version under prefix changed")
    expect_error(lambda: resolve(folder, "v2", {"other": prefix}), KeyError, "no entry")
    expect_error(lambda: resolve(folder, "v2", {name: name}), ValueError, missing)
    expect_error(lambda: resolve(folder, "v2", {name: "../" + prefix}), ValueError, "basename")
    expect_error(lambda: resolve(folder, "v2", [prefix]), TypeError, "must be an object")

    result["requested_v2"], new_patches = sample(current)
    cache_check(original_patches, new_patches)
    result["cache"] = "rejected v1, restored v2"
    coarse = compare_masks(old, current, 5)
    result["level5"] = coarse
    result["level0"] = {
        key: compare_masks(old, current, 0, *yx) for key, yx in coarse["probe_chunks"].items()}
    return result


def verify_example(root, results):
    """Use the five segments together and exercise the shipped JSON fragment."""
    cfg = json.loads(Path(__file__).with_name("example-v2.json").read_text())
    dataset, = cfg["datasets"]
    dataset["segments_path"] = str(root / dataset["segments_path"])
    dataset["surface_volume_paths"] = {
        name: str(root / path) for name, path in dataset["surface_volume_paths"].items()}
    resolved = gather_segments(InkDataConfig.from_mapping(cfg))
    check([s.segment_name for s in resolved] == dataset["segments"], "incomplete selection")
    for seg in resolved:
        actual, _ = sample(seg)
        reference = results[f"ink/1667/{seg.segment_name}"]["requested_v2"]
        check(actual == reference, "batch and single-segment discovery differ")
    print("PASS | Five-segment example reproduces all five individual splits.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tree", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--patched", action="store_true")
    args = parser.parse_args()
    InkDataConfig, gather_segments, find_segment_patches, patch_cache, exclude_validation_voxels = (
        import_villa(args.tree.resolve()))
    results = {}
    for folder in sorted(args.root.glob("ink/*/*_2um")):
        case = folder.relative_to(args.root).as_posix()
        results[case] = evaluate(folder, args.patched)
        print(case, "PASS", flush=True)
    check(len(results) == 7, "expected six v2 cases plus one negative control")
    if args.patched:
        verify_example(args.root, results)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
