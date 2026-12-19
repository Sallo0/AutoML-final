"""Build the entry file and source archive for a Spark job."""

import argparse
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

SOURCE = Path(__file__).resolve().parents[1] / "src"
PACKAGE = "chicago_taxi"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist/spark"))
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)

    entry = SOURCE / PACKAGE / "pipeline.py"
    copyfile(entry, output / entry.name)
    with ZipFile(output / f"{PACKAGE}.zip", "w", compression=ZIP_DEFLATED) as archive:
        for source_file in sorted((SOURCE / PACKAGE).rglob("*.py")):
            archive.write(source_file, source_file.relative_to(SOURCE))


if __name__ == "__main__":
    main()
