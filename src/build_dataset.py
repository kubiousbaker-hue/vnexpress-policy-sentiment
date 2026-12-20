"""Gộp các đợt crawl thành một bộ dữ liệu bình luận duy nhất."""
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
ROUNDS = {1: "comments_raw.csv", 2: "comments_raw_round2.csv"}
OUTPUT = RAW_DIR / "comments_all.csv"


def main() -> None:
    frames = []
    for round_no, name in ROUNDS.items():
        df = pd.read_csv(RAW_DIR / name, dtype={"comment_id": str, "article_id": str})
        df["crawl_round"] = round_no
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    before = len(data)
    data = data.drop_duplicates("comment_id").drop_duplicates(["article_id", "comment"])
    data = data.sort_values(["policy_group", "article_id", "likes"], ascending=[True, True, False])
    data.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    print(f"Gop {before} dong, bo {before - len(data)} dong trung, con {len(data)} binh luan")
    print(f"So bai bao: {data['article_id'].nunique()}")
    print(data["policy_group"].value_counts().to_string())
    print(f"Da luu vao {OUTPUT}")


if __name__ == "__main__":
    main()
    