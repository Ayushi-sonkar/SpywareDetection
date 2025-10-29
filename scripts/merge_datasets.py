import pandas as pd
import os
import glob

# Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
NSL_DIR = os.path.join(DATA_DIR, "NSL-KDD")
CIC_DIR = os.path.join(DATA_DIR, "cic-ids")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "merged.csv")


# Column names for NSL-KDD (41 features + label)
NSL_COLUMNS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent",
    "hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds","is_host_login","is_guest_login",
    "count","srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count","dst_host_same_srv_rate",
    "dst_host_diff_srv_rate","dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
    "dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
    "label"
]


def clean_cols(df):
    """normalize column names"""
    df.columns = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    return df


def read_nsl(nsl_dir):
    """Read NSL-KDD dataset from CSV"""
    train = pd.read_csv(os.path.join(nsl_dir, "KDDTrain+.csv"), header=None, names=NSL_COLUMNS)
    test = pd.read_csv(os.path.join(nsl_dir, "KDDTest+.csv"), header=None, names=NSL_COLUMNS)
    df = pd.concat([train, test], ignore_index=True)
    df = clean_cols(df)
    df["label"] = df["label"].apply(lambda x: "Normal" if str(x).lower() == "normal" else "Attack")
    df["source"] = "NSL-KDD"
    return df


def read_cic(cic_dir):
    """Read CICIDS2017 dataset from Parquet files"""
    files = glob.glob(os.path.join(cic_dir, "*.parquet"))
    frames = []
    for f in files:
        print("Reading:", f)
        tmp = pd.read_parquet(f)
        tmp = clean_cols(tmp)

        # find label column
        label_col = None
        for candidate in ["label", "class", "attack", "attack_label"]:
            if candidate in tmp.columns:
                label_col = candidate
                break

        if not label_col:
            print(f"[WARN] {os.path.basename(f)} has no label column, skipping")
            continue

        tmp = tmp.rename(columns={label_col: "label"})
        tmp["label"] = tmp["label"].apply(lambda x: "Normal" if str(x).upper() == "BENIGN" else "Attack")
        tmp["source"] = os.path.basename(f)
        frames.append(tmp)

    if not frames:
        raise RuntimeError("No CICIDS2017 files found")
    return pd.concat(frames, ignore_index=True)


def main():
    print("Loading NSL-KDD...")
    nsl = read_nsl(NSL_DIR)
    print("NSL shape:", nsl.shape)

    print("Loading CICIDS2017...")
    cic = read_cic(CIC_DIR)
    print("CIC shape:", cic.shape)

    print("Merging datasets...")
    merged = pd.concat([nsl, cic], ignore_index=True, sort=False)

    # Fill NaN values with 0
    merged = merged.fillna(0)

    print("Saving merged dataset to:", OUT_PATH)
    merged.to_csv(OUT_PATH, index=False)
    print("✅ Done. Final shape:", merged.shape)


if __name__ == "__main__":
    main()
