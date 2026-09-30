#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd


def parse_boolish(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()

    return value in {"true", "1", "yes", "y", "t"}


def write_fasta_files(df, out_dir, split_name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, row in df.reset_index(drop=True).iterrows():
        seq = str(row["sequence"]).strip()
        target = row["target"]

        fasta_path = out_dir / f"{split_name}_{i:05d}.fa"

        with open(fasta_path, "w") as f:
            f.write(f">{split_name}_{i:05d}|target={target}\n")
            f.write(seq + "\n")

    print(f"[DONE] Wrote {len(df)} FASTA files to: {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_base_dir", required=True)

    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)

    required_base_cols = {"sequence", "target"}
    missing_base = required_base_cols - set(df.columns)
    if missing_base:
        raise KeyError(f"Missing required columns: {missing_base}")

    # Case 1: CSV has set + validation columns
    if "set" in df.columns and "validation" in df.columns:
        df["set_lower"] = df["set"].astype(str).str.strip().str.lower()
        df["validation_bool"] = df["validation"].apply(parse_boolish)

        train_df = df[
            (df["set_lower"] == "train") &
            (df["validation_bool"] == False)
        ].copy()

        valid_df = df[
            (df["set_lower"] == "train") &
            (df["validation_bool"] == True)
        ].copy()

        test_df = df[
            df["set_lower"] == "test"
        ].copy()

    # Case 2: CSV has split column
    elif "split" in df.columns:
        df["split_lower"] = df["split"].astype(str).str.strip().str.lower()

        train_df = df[df["split_lower"] == "train"].copy()

        valid_df = df[
            df["split_lower"].isin(["val", "valid", "validation"])
        ].copy()

        test_df = df[df["split_lower"] == "test"].copy()

    else:
        raise KeyError(
            "Could not identify split columns. Expected either "
            "('set' and 'validation') or 'split'. "
            f"Available columns: {list(df.columns)}"
        )

    output_base_dir = Path(args.output_base_dir)

    write_fasta_files(train_df, output_base_dir / "train", "train")
    write_fasta_files(valid_df, output_base_dir / "valid", "valid")
    write_fasta_files(test_df, output_base_dir / "test", "test")


if __name__ == "__main__":
    main()