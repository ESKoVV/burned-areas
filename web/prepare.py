"""Build the public demo from the CaBuAr study archive and the pinned ChaBuD HDF5."""
import argparse
import base64
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import zipfile

import h5py
import hdf5plugin
import joblib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "site/data"
SAMPLES = [
    ("ee31cbad-6974-4bbc-be80-1fddfe4abdf0_10", "Крупная гарь"),
    ("b2bb8365-9ec0-406c-b94d-93e13053463c_0", "Локальный пожар"),
    ("ee31cbad-6974-4bbc-be80-1fddfe4abdf0_13", "Ложное срабатывание"),
    ("4be10850-0b79-4aa8-ad9e-29fa5c83e60e_0", "Малый очаг"),
]
def export_model(archive):
    bundle = joblib.load(io.BytesIO(archive.read("model.joblib")))
    forest = bundle["model"]
    with gzip.open(DATA / "forest.gz", "wb", compresslevel=8) as stream:
        stream.write(struct.pack("<I", len(forest.estimators_)))
        for estimator in forest.estimators_:
            tree = estimator.tree_
            stream.write(struct.pack("<I", tree.node_count))
            for arr in [tree.children_left, tree.children_right, tree.feature]:
                stream.write(arr.astype("<i4").tobytes())
            stream.write(tree.threshold.astype("<f8").tobytes())
            values = tree.value[:, 0]
            stream.write((values[:, 1] / values.sum(axis=1)).astype("<f8").tobytes())

def export_samples(hdf, archive):
    with hdf.open("rb") as stream:
        assert hashlib.file_digest(stream, "md5").hexdigest() == "a70bb7e4a2788657c2354c4c3d9296fe"
    rows = {r["patch"]:r for r in csv.DictReader(io.StringIO(archive.read("split.csv").decode()))}
    scenes = []
    with h5py.File(hdf) as data:
        for i, (patch, title) in enumerate(SAMPLES, 1):
            row = rows[patch]
            assert row["split"] == "test"
            group = data[patch]
            pre, post = group["pre_fire"][:], group["post_fire"][:]
            mask = group["mask"][:].squeeze(-1)
            key = f"scene-{i}"
            np.savez_compressed(DATA / f"{key}.npz", pre_fire=pre, post_fire=post, mask=mask)
            # For built-in scenes the browser needs six of the twelve channels.
            # Grouping high and low bytes improves lossless compression.
            selected = [1,2,3,7,10,11]
            planes = np.concatenate([im[..., selected].transpose(2,0,1) for im in (pre, post)])
            byteplanes = np.ascontiguousarray(planes, dtype="<u2").view(np.uint8).reshape(-1,2).T
            payload = struct.pack("<HH", pre.shape[1], pre.shape[0]) + byteplanes.tobytes() + np.packbits(mask).tobytes()
            (DATA / f"{key}.bin.gz").write_bytes(gzip.compress(payload,compresslevel=6,mtime=0))
            if i == 1:
                rgb = post[..., [3,2,1]].astype(float)
                lo, hi = np.percentile(rgb, [2,98], axis=(0,1))
                pic = Image.fromarray((255*np.clip((rgb-lo)/np.maximum(hi-lo,1),0,1)).astype("uint8"))
                pic.save(DATA / "cover.jpg",quality=90)
                photo = base64.b64encode((DATA / "cover.jpg").read_bytes()).decode("ascii")
                (DATA / "cover.svg").write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">'
                    f'<image width="512" height="512" href="data:image/jpeg;base64,{photo}"/></svg>'
                )
            scenes.append(dict(id=key, input=f"{key}.bin.gz", title=title, tile=row["tile"], before=row["before"][:10],
                               after=row["after"][:10], patch=patch))
    (DATA / "scenes.json").write_text(json.dumps(scenes,ensure_ascii=False,indent=2))
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5",type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(ROOT.parent / "burned_area_results.zip") as archive:
        export_model(archive)
        if args.hdf5: export_samples(args.hdf5,archive)
