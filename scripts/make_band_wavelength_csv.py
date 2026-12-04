#!/usr/bin/env python3

from pathlib import Path
import csv
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_TXT = PROJECT_ROOT / "configs" / "bands.txt"
OUTPUT_CSV = PROJECT_ROOT / "outputs" / "band_matching_record" / "band_wavelength_table.csv"


def main():
    if not INPUT_TXT.exists():
        raise FileNotFoundError(f"Cannot find {INPUT_TXT}")

    wavelengths = []
    with open(INPUT_TXT, "r") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                wavelengths.append(float(s))
            except ValueError:
                raise ValueError(f"Invalid wavelength on line {line_no}: {s}")

    print(f"[INFO] Loaded {len(wavelengths)} wavelengths from {INPUT_TXT}")

    if len(wavelengths) != 2056:
        raise RuntimeError(
            f"Expected 2056 wavelengths to match the tif band count, got {len(wavelengths)}"
        )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["band_index_1based", "wavelength_nm"])
        writer.writeheader()

        for i, wavelength in enumerate(wavelengths, start=1):
            writer.writerow({
                "band_index_1based": i,
                "wavelength_nm": wavelength,
            })

    print(f"[OK] Saved band wavelength table to: {OUTPUT_CSV}")
    print(f"[INFO] First band: band 1 -> {wavelengths[0]} nm")
    print(f"[INFO] Last band : band {len(wavelengths)} -> {wavelengths[-1]} nm")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
