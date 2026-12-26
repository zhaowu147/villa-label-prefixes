# Select the v2 ink labels that villa skips

In PHerc1667 w029, the image directory ends in `_2um`. The v2 ink, supervision and validation files omit that suffix. Ask the original loader for v2 and it raises an error. Leave the version unspecified and it warns, then picks v1 with no validation mask. All 1,446 supervised v1 pixels on the measured plane fall inside the area v2 reserves for validation.

[The patch](villa.patch) lets the person preparing a run name the label prefix for each segment in the dataset config. The six affected directories now accept a coordinated v2 request without moving, duplicating or renaming the underlying data. Existing configs keep their original choices. No name heuristics run in the background.

![Original and patched label selection with candidate counts on all six affected segments](evidence/comparison.png)

## What changes in a run

On [villa c8f4980973](https://github.com/ScrollPrize/villa/tree/c8f498097390750cf514c4029281f332ed863a15), the same explicit v2 config failed on all six directories before the patch. With the patch it resolved six matching triplets. The test also tried a seventh segment, w013, which has no v2 pair. Both loaders refused it. The default selections, warnings and patch coordinate digests were unchanged.

For a separate comparison, a working default v1 run gave 8,437 training candidates and no validation candidates. Opting into v2 gave 11,213 training and 5,117 validation candidates. The additional supervision comes from the published v2 labels. The patch makes those labels selectable. PHerc0009B had **fewer** training candidates, from 996 to 901, and its previously reported image alignment issue remains unresolved.

Across the six level-5 label midplanes, 24,706 of 197,268 v1 supervision pixels intersect the v2 validation mask. That is a cross-version comparison. It does not establish leakage in a v1 experiment. With v2 selected, villa's exclusion function kept 404,101 supervised training pixels separate from 73,189 validation pixels. Surrounding image context may still overlap between crops.

| Measured evidence | Scope |
|---|---|
| [Run log](evidence/run.txt) | Original error, selected filenames, negative control and cache checks |
| [Level 5 counts](evidence/level5.csv) | Complete coarse midplanes across the six cases |
| [Level 0 probes](evidence/level0.csv) | Twelve 128 × 128 windows with native image and mask counts |
| [Full results](evidence/results.json) | Exact selected names, baseline warnings, patch digests and per-case counts |

## Apply it to a local villa checkout

Use a clean checkout of the [tested revision](https://github.com/ScrollPrize/villa/commit/c8f498097390750cf514c4029281f332ed863a15). Run these commands at its root, replacing the patch path.

```sh
git apply --check /path/to/villa.patch
git apply /path/to/villa.patch
```

For a local copy of the ink dataset, merge the following fields into your own flat data config. The prefix excludes the label kind, version and extension.

```json
{
  "label_version": "v2",
  "datasets": [{
    "segments_path": "/data/ink/1667",
    "segments": ["w029_20251212185248662_2um"],
    "volume_scale": 0,
    "label_prefixes": {
      "w029_20251212185248662_2um": "w029_20251212185248662"
    }
  }]
}
```

[example-v2.json](example-v2.json) is the tested five-segment data config for PHerc1667. Its paths are relative to the directory containing `ink/`. It uses explicit flat surface paths. It omits w013 and PHerc0009B. The file covers discovery only. A full training run also needs complete data, a training recipe and the usual villa installation.

A nonempty map must cover every selected segment. The loader still searches just that segment's directory. Omit the map to retain directory-name matching. Set `label_version` explicitly for a coordinated ink and supervision pair. As in upstream villa, validation is optional and an unpinned version chooses the highest version independently for each label kind. Check the actual validation file and image registration before training. Do not silently change the label version of a historical reproduction.

## Reproduce the comparison on CPU

Use Python 3.12 and Git. Review the [ink dataset terms](https://dl.ash2txt.org/LICENSE.txt) before requesting files. The following commands run from this directory and work without a GitHub or Hugging Face login on the public snapshot used here.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --fetch
python reproduce.py
```

The first run fetches a pinned source subset and about 10.06 MB of public objects excluding dependencies and transfer overhead. There are many small files, so the first run may take several minutes. Subsequent runs work offline. Use `--cache /path/to/private-cache` on both commands to keep the files elsewhere. Keep the cache private and outside any submission.

The runner verifies SHA-256 digests, stages only pinned paths, applies the patch to a temporary copy and compares the resulting JSON with the archived measurements. It checks explicit v1, missing v2, malformed and incomplete mappings, unchanged defaults, exact triplet selection, worker serialization, stale cache rejection, fresh cache reuse and agreement between batch and single-segment discovery. The expected output ends with `PASS`. To redraw the chart, optionally install Pillow and run `python figure.py` with Avenir Next or DejaVu Sans installed.

## Measurement boundaries

- Inputs were read anonymously on 26 December 2026 UTC. [sample.json](sample.json) lists public object paths, sizes, digests and confirmed sparse absences. [villa.json](villa.json) pins the upstream source. There is no raw dataset in this distribution.
- The small test imports the original configuration, segment discovery, default patch discovery and cache modules from the pinned tree. Zarr 2 opens the local arrays through the patch finder's callback. Only the pure NumPy function `exclude_validation_voxels` is extracted from the pinned normalization module using Python's AST. The full package and its native renderer are unnecessary for this check.
- The flat finder uses level-0 shapes, a level-5 discovery scan, 17 × 256 × 256 crops, overlap 0.5 and minimum labeled coverage 0.02. It reads the midplane of each label store. Numbers are candidates before loading or augmentation. They are specific to these settings.
- The sparse level-5 snapshot includes every listed chunk of the five relevant masks per case. Each of the 31 absent native mask chunks was checked by HTTP 404 and a parent-directory listing. The arrays specify a zero fill value. The native probes use the chunks containing coarse supervised pixels nearest the coordinate-wise median of each of two regions, v1 supervision and v2 training outside v1. They test specific transitions, not generalization. A probe can span multiple categories.
- In w029, the native window starting at row 13,696 and column 28,416 had 16,384 supervised v1 pixels. All 16,384 belong to v2 validation. The other native w029 probe, at row 18,560 and column 19,968, contains 12,521 v2 training pixels and 3,863 validation pixels. Neither was a measurement of recognition accuracy.
- This work does not realign geometry, fix the separate [HF65 mesh issue](https://github.com/ScrollPrize/villa/issues/2370), train a model or claim newly recovered writing. The full trainer, native 3D projection, upstream test suite and community adoption have not been evaluated.

## Prior work, credit and access

The label selection problem is documented in [issue 3159, item 5](https://github.com/ScrollPrize/villa/issues/3159). The [original investigation by stantheman0128](https://github.com/ScrollPrize/villa/pull/2140#issuecomment-6534603173) already reported the w029 overlap. Its [reproduction scripts](https://github.com/ScrollPrize/villa/pull/2140#issuecomment-6546195699) use a different villa revision and configuration, so the candidate counts need not match. [PR 2140](https://github.com/ScrollPrize/villa/pull/2140) added an unused-mask warning. This change supplies an explicit selection mechanism. The separate T2 migration problem already has a [community implementation](https://github.com/Artriai/InkRelay).

Data credit goes to the Vesuvius Challenge team and annotators, [ink-labels](https://scrollprize.org/data/datasets/ink-labels-README.md), [scrollprize/datasets](https://huggingface.co/buckets/scrollprize/datasets/tree/ink), PHerc1667 and PHerc0009B. See Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, [dataset citation](https://scrollprize.org/data#how-to-cite). The [dataset-specific terms](https://dl.ash2txt.org/LICENSE.txt) apply separately. No ink images, CT imagery, text or interpretation are reproduced here.

The code in this package uses the [MIT license](LICENSE). Upstream code and patch context retain [villa's license](VILLA-LICENSE). The MIT license does not cover the Vesuvius Challenge datasets. The sample manifest contains only public object paths, sizes, checksums and a list of missing chunks.

## AI disclosure

AI coding agents implemented the patch, ran the checks and prepared this report. This is an independent experiment. No human validation, upstream endorsement or prize submission is implied.
