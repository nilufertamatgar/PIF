import pandas as pd
from pathlib import Path

INPUT_CSV = "/dapustor/nilufer/ProteinMPNN/flip2_data/csvs/imine_reductase_two_to_many.csv"
OUTPUT_DIR = Path("/dapustor/nilufer/ProteinMPNN/esm_emb/IRED_fastas")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_CSV)

# --- basic checks ---
for col in ["sequence", "set", "validation"]:
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found. Available: {list(df.columns)}")

set_col = df["set"].astype(str).str.lower()
val_col = df["validation"].astype(bool)

# --- define the three splits (matches PositiveSequencePool convention) ---
splits = {
    "train": df[(set_col == "train") & (~val_col)],
    "valid": df[(set_col == "train") & (val_col)],
    "test":  df[set_col == "test"],
}

# --- write one FASTA per split ---
for split_name, split_df in splits.items():
    out_path = OUTPUT_DIR / f"{split_name}.fa"
    n = 0
    with open(out_path, "w") as f:
        for idx, row in split_df.iterrows():
            seq = str(row["sequence"]).strip()
            if not seq:
                continue
            # header includes original row index + target, so each score maps back
            header = f">{split_name}_{idx}_target_{row['target']}"
            f.write(f"{header}\n{seq}\n")
            n += 1
    print(f"{split_name}: wrote {n} sequences -> {out_path}")

print("\nSplit sizes:")
for split_name, split_df in splits.items():
    print(f"  {split_name}: {len(split_df)} rows")