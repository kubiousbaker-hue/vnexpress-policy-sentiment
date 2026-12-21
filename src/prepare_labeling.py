"""Chuẩn bị dữ liệu gán nhãn: file nhập Label Studio và mẫu 150 câu để đo độ đồng thuận."""
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from sklearn.model_selection import train_test_split

INPUT = Path("data/raw/comments_all.csv")
OUT_DIR = Path("data/labeled")
LABELS = ["Tích cực", "Tiêu cực", "Trung tính", "Loại bỏ"]
TASK_COLUMNS = ["comment_id", "policy_group", "article_title", "comment"]
AGREEMENT_SIZE = 150
SEED = 42


def write_agreement_sheet(sample: pd.DataFrame, path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "gan_nhan"
    ws.append(["comment_id", "nhom_chinh_sach", "tieu_de_bai", "binh_luan", "nhan", "khong_chac"])
    for row in sample[TASK_COLUMNS].itertuples(index=False):
        ws.append([*row, None, None])

    last = len(sample) + 1
    label_list = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    unsure_list = DataValidation(type="list", formula1='"x"', allow_blank=True)
    ws.add_data_validation(label_list)
    ws.add_data_validation(unsure_list)
    label_list.add(f"E2:E{last}")
    unsure_list.add(f"F2:F{last}")

    for col, width in {"A": 12, "B": 20, "C": 40, "D": 80, "E": 14, "F": 12}.items():
        ws.column_dimensions[col].width = width
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
    for col in ("C", "D"):
        for cell in ws[col][1:]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    wb.save(path)


def main() -> None:
    data = pd.read_csv(INPUT, dtype={"comment_id": str, "article_id": str})
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tasks = data[TASK_COLUMNS].sample(frac=1, random_state=SEED)
    tasks.to_csv(OUT_DIR / "labelstudio_tasks.csv", index=False, encoding="utf-8")

    _, sample = train_test_split(
        data, test_size=AGREEMENT_SIZE, stratify=data["policy_group"], random_state=SEED
    )
    sample = sample.sample(frac=1, random_state=SEED)
    sample[["comment_id"]].to_csv(OUT_DIR / "agreement_150_ids.csv", index=False)
    write_agreement_sheet(sample, OUT_DIR / "agreement_150.xlsx")

    print(f"Label Studio: {len(tasks)} cau -> {OUT_DIR / 'labelstudio_tasks.csv'}")
    print(f"Mau dong thuan: {len(sample)} cau -> {OUT_DIR / 'agreement_150.xlsx'}")
    print(sample["policy_group"].value_counts().to_string())


if __name__ == "__main__":
    main()