"""Build the data folder the system needs from your own ecoinvent 3.7 cut-off files.

    python setup/build_data.py <folder with your ecoinvent 3.7 files>

The folder must hold (as downloaded from ecoinvent):
    ecoinvent 3.7_cutoff_ecoSpold02.7z
    ecoinvent 3.7_cutoff_lcia_ecoSpold02.7z
    activity_overview_3.7_allocation_cut_off_public.xlsx

Steps (each is skipped when its output already exists):
    1. unpack the two ecoSpold archives          -> data/ecoinvent37_source/extracted/
    2. build the search index with LCIA results  -> data/ecoinvent37/mapping_index.sqlite
    3. write the activity catalogue              -> data/ecoinvent37/catalogue_records.jsonl
    4. download the sentence-embedding model     -> data/models/all-MiniLM-L6-v2/
    5. build the search features                 -> data/ecoinvent37/proxy_features_ei37_v1.sqlite

Set PCF_DATA_DIR to put the data folder elsewhere. Nothing here leaves your machine except the model download
from Hugging Face.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PCF_DATA_DIR") or REPO / "data").absolute()
SNAP = DATA / "ecoinvent37"
MODEL = DATA / "models" / "all-MiniLM-L6-v2"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
OVERVIEW = "activity_overview_3.7_allocation_cut_off_public.xlsx"


def run(*args):
    print("+", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, "-X", "utf8", "-B", *map(str, args)], check=True,
                   env=dict(os.environ, PCF_DATA_DIR=str(DATA)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ecoinvent_dir", type=Path, help="folder with the ecoinvent 3.7 files listed above")
    args = parser.parse_args()
    source = args.ecoinvent_dir.resolve()
    missing = [n for n in ("ecoinvent 3.7_cutoff_ecoSpold02.7z", "ecoinvent 3.7_cutoff_lcia_ecoSpold02.7z", OVERVIEW)
               if not (source / n).is_file()]
    if missing:
        raise SystemExit("missing in " + str(source) + ": " + ", ".join(missing))
    scripts = REPO / "system" / "mapping_agent" / "scripts"

    if not (SNAP / "mapping_index.sqlite").is_file():
        run(scripts / "ecoinvent_index.py", source)
    catalogue = SNAP / "catalogue_records.jsonl"
    if not catalogue.is_file():
        run(REPO / "benchmarks" / "mapping" / "build_catalogue.py", source / OVERVIEW, "--output", catalogue)
    if not (MODEL / "model.safetensors").is_file():
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=MODEL)
    if not (SNAP / "proxy_features_ei37_v1.sqlite").is_file():
        run(scripts / "ecoinvent_features.py")
    print("data ready in", DATA)


if __name__ == "__main__":
    main()
