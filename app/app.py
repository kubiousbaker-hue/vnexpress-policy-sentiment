"""Chạy ứng dụng bằng Python 3.13 trong thư mục NLP CK."""

import argparse
import asyncio
import csv
import io
import logging
import re
import secrets
import sys
import time
import unicodedata
import webbrowser
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tornado.web
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

sys.dont_write_bytecode = True
from sentiment import SentimentEngine
from article import fetch_article

APP_DIR = Path(__file__).resolve().parent
PROJECT = APP_DIR if getattr(sys, "frozen", False) else APP_DIR.parent
TEST_FILE = PROJECT / "data" / "test.csv"
MAX_BYTES = 10 * 1024 * 1024
MAX_ROWS = 5000
MAX_CHARS = 10000

# Tên cột trong tệp của nhóm và các cách viết thường gặp trong Excel.
COLUMNS = {
    "comment": ["comment", "bình luận", "nội dung bình luận", "text", "nội dung"],
    "label": ["label", "nhãn", "nhãn nhóm", "nhãn trong tệp", "sentiment", "nhãn cảm xúc"],
    "policy_group": ["policy_group", "nhóm chính sách", "chủ đề"],
    "article_title": ["article_title", "tiêu đề", "tiêu đề bài báo"],
    "article_id": ["article_id", "mã bài báo"],
    "comment_id": ["comment_id", "mã bình luận"],
    "text_normalized": ["text_normalized"],
    "text_clean": ["text_clean"],
    "split": ["split", "tập"],
}


def key(text):
    text = unicodedata.normalize("NFD", str(text).strip().lower().replace("đ", "d"))
    plain = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[\s_]+", " ", plain)


def read_file(name, content):
    if not content or len(content) > MAX_BYTES:
        raise ValueError("Tệp trống hoặc lớn hơn 10 MB. Hãy chọn tệp khác.")

    options = dict(dtype=str, keep_default_na=False, nrows=MAX_ROWS + 1)
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("Hãy lưu CSV dưới dạng UTF-8 hoặc dùng tệp Excel .xlsx.") from None
        first = text.lstrip().splitlines()
        if not first:
            raise ValueError("CSV trống. Hãy chọn tệp có bình luận.")
        separator = max([",", ";", "\t"], key=first[0].count)
        try:
            return pd.read_csv(io.StringIO(text), sep=separator, **options)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error):
            raise ValueError("Hãy kiểm tra tiêu đề cột và dấu phân tách của CSV.") from None

    if suffix != ".xlsx":
        raise ValueError("Ứng dụng nhận tệp .csv hoặc .xlsx.")
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if sum(item.file_size for item in archive.infolist()) > 50 * 1024 * 1024:
                raise ValueError("Tệp Excel quá lớn sau khi giải nén.")
        return pd.read_excel(io.BytesIO(content), engine="openpyxl", **options)
    except Exception:
        raise ValueError("Không đọc được Excel. Hãy dùng tệp .xlsx hợp lệ, không đặt mật khẩu.") from None


def prepare(frame, labels):
    if not 0 < len(frame) <= MAX_ROWS:
        raise ValueError("Tệp cần có từ 1 đến 5.000 bình luận.")
    if len(frame.columns) > 100:
        raise ValueError("Hãy chọn bảng có tối đa 100 cột.")

    selected = {}
    for target, aliases in COLUMNS.items():
        accepted = {key(alias) for alias in aliases}
        hits = [col for col in frame if key(col) in accepted]
        if len(hits) > 1:
            raise ValueError(f"Có nhiều cột cho {target}. Hãy giữ một cột duy nhất.")
        if hits:
            selected[hits[0]] = target

    table = frame[list(selected)].rename(columns=selected).fillna("").astype(str)
    if "comment" not in table and not {"text_normalized", "text_clean"} <= set(table):
        raise ValueError("Thiếu cột comment hoặc Bình luận. Bạn có thể dùng tệp mẫu test.csv.")

    warnings = []
    if "split" in table:
        mask = table["split"].map(key).isin(["test", "kiem thu"])
        if not mask.any():
            raise ValueError("Cột Tập không có dòng Test. Hãy chọn đúng tập kiểm thử.")
        if not mask.all():
            warnings.append(f"Chỉ chấm {mask.sum()} dòng Test trong {len(table)} dòng đã tải.")
        table = table.loc[mask].copy()

    for col in ["comment"] if "comment" in table else ["text_normalized", "text_clean"]:
        lengths = table[col].str.strip().str.len()
        if lengths.eq(0).any() or lengths.gt(MAX_CHARS).any():
            raise ValueError(f"Cột {col} có ô trống hoặc vượt 10.000 ký tự.")

    if "comment_id" in table:
        ids = table["comment_id"].str.strip()
        if ids[ids.ne("")].duplicated().any():
            raise ValueError("Mã bình luận bị lặp. Hãy kiểm tra lại tệp trước khi chấm.")

    answers = None
    if "label" in table and table["label"].str.strip().ne("").any():
        names = {key(label): i for i, label in enumerate(labels)}
        names.update({"negative": 0, "neutral": 1, "positive": 2})
        values = table["label"].map(key)
        invalid = ~values.isin(names)
        if invalid.any():
            rows = ", ".join(str(i + 2) for i in table.index[invalid][:5])
            raise ValueError(
                f"Có {invalid.sum()} nhãn trống hoặc sai ở dòng {rows}. "
                "Dùng Tiêu cực, Trung tính hoặc Tích cực."
            )
        answers = values.map(names).to_numpy(dtype=int)
        if len(set(answers)) < len(labels):
            warnings.append("Tệp thiếu lớp. Macro tính trên cả ba nhãn, quy ước chia cho 0 trả về 0.")
        table["label"] = [labels[i] for i in answers]
    return table.reset_index(drop=True), answers, warnings


def evaluate(truth, predicted, n_labels):
    indexes = np.arange(n_labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=indexes, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "correct": int((truth == predicted).sum()),
        "matrix": confusion_matrix(truth, predicted, labels=indexes).tolist(),
        "classes": [
            {"precision": float(p), "recall": float(r), "f1": float(f), "count": int(n)}
            for p, r, f, n in zip(precision, recall, f1, support)
        ],
    }


def known_texts(split):
    table = pd.read_csv(PROJECT / "data" / f"{split}.csv", dtype=str, keep_default_na=False)
    return set(table["comment"].str.strip())


class Lab:
    def __init__(self):
        self.engine = SentimentEngine(PROJECT)
        self.names = sorted(self.engine.val_scores, key=self.engine.val_scores.get, reverse=True)
        self.train = known_texts("train")
        self.val = known_texts("val")

    def analyze(self, payload, job):
        started = time.perf_counter()
        mode = payload["mode"]
        article = None

        def progress(done, total):
            job["progress"] = [int(done), int(total)]

        if mode == "article":
            job["phase"] = "fetch"
            article = fetch_article(payload["url"], progress=progress, limit=500)
            name = article["title"]
            frame = pd.DataFrame(article["comments"])[["comment_id", "comment"]]
            frame["article_id"] = article["article_id"]
        elif mode == "single":
            name = "Một bình luận"
            frame = pd.DataFrame([{
                "comment": payload["text"], "policy_group": payload["topic"]
            }])
        elif mode == "demo":
            name = TEST_FILE.name
            frame = read_file(name, TEST_FILE.read_bytes())
        else:
            name = payload["filename"]
            frame = read_file(name, payload["content"])

        labels = list(self.engine.labels)
        table, truth, warnings = prepare(frame, labels)
        count = len(table)
        if article is not None:
            warnings.extend(article["warnings"])
        elif "comment" in table and mode != "single":
            texts = table["comment"].str.strip()
            seen = texts.isin(self.train | self.val).sum()
            if seen > 0:
                warnings.append(
                    f"{seen} bình luận trùng nội dung Train hoặc Validation. "
                    "Kết quả này không đại diện cho một tập kiểm thử độc lập."
                )

        job["phase"] = "predict"
        progress(0, count)
        # Cách ly nhãn, mã bài và các trường mô tả khỏi đầu vào của cả bốn mô hình.
        fields = ["comment", "policy_group", "text_normalized", "text_clean"]
        inputs = table[[col for col in fields if col in table]]
        predictions = self.engine.predict(inputs, progress=progress)
        models = []
        for model in self.names:
            pred = np.asarray(predictions[model], dtype=int)
            if pred.shape != (count,) or not np.isin(pred, range(len(labels))).all():
                raise RuntimeError("Sai kích thước hoặc mã nhãn đầu ra.")
            data = {
                "name": model, "val": float(self.engine.val_scores[model]), "pred": pred.tolist()
            }
            if truth is not None:
                data.update(evaluate(truth, pred, len(labels)))
            models.append(data)

        def values(col):
            return table[col].tolist() if col in table else []

        articles = values("article_id") or values("article_title")
        result = {
            "file": name, "mode": mode, "count": count, "labels": labels,
            "best": self.engine.best_name, "features": int(self.engine.feature_count),
            "truth": truth.tolist() if truth is not None else None, "models": models,
            "texts": values("comment") or values("text_normalized"),
            "ids": values("comment_id"), "titles": values("article_title"),
            "articles": len(set(articles) - {""}), "warnings": warnings,
            "seconds": round(time.perf_counter() - started, 2),
        }
        if article is not None:
            result["article"] = {
                field: article[field] for field in ("url", "title", "article_id", "total")
            }
        if mode == "single":
            result["probabilities"] = list(map(float, self.engine.mlp_probabilities))
        return result


# Excel chỉ chứa thông tin của lượt chạy hiện tại, không ghi vào thư mục dữ liệu.
def export_excel(result):
    truth, labels = result["truth"], result["labels"]
    columns = {}
    if result["ids"]:
        columns["Mã bình luận"] = result["ids"]
    if result["titles"]:
        columns["Tiêu đề"] = result["titles"]
    if "article" in result:
        columns["Tiêu đề"] = [result["article"]["title"]] * result["count"]
        columns["Link bài báo"] = [result["article"]["url"]] * result["count"]
    columns["Bình luận"] = result["texts"]
    if truth is not None:
        columns["Nhãn trong tệp"] = [labels[t] for t in truth]
    ranking = []
    for model in result["models"]:
        name = model["name"]
        columns[name] = [labels[t] for t in model["pred"]]
        row = {"Mô hình": name, "Mặc định": "Có" if name == result["best"] else "Không",
               "Macro-F1 Validation": model["val"]}
        if truth is not None:
            row.update({
                "Số câu đúng": model["correct"], "Accuracy": model["accuracy"],
                "Precision macro": model["precision"], "Recall macro": model["recall"],
                "Macro-F1": model["f1"],
            })
        if "article" in result:
            for idx, label in enumerate(labels):
                count = model["pred"].count(idx)
                row[label] = count
                row["Tỷ lệ " + label.lower()] = count / result["count"]
        ranking.append(row)

    output = io.BytesIO()
    # Ngăn Excel diễn giải nội dung bình luận như công thức hoặc liên kết tự động.
    options = {"strings_to_formulas": False, "strings_to_urls": False}
    with pd.ExcelWriter(output, engine="xlsxwriter", engine_kwargs={"options": options}) as writer:
        wb = writer.book
        header = wb.add_format({
            "bold": True, "font_color": "white", "bg_color": "#24344A", "valign": "vcenter"
        })
        percent = wb.add_format({"num_format": "0.00%"})
        overview = "Thống kê" if "article" in result else "So sánh"
        for tab, frame in [(overview, pd.DataFrame(ranking)), ("Dự đoán", pd.DataFrame(columns))]:
            frame.to_excel(writer, sheet_name=tab, index=False, header=False, startrow=1)
            sheet = writer.sheets[tab]
            sheet.write_row(0, 0, frame.columns.tolist(), header)
            sheet.set_row(0, 26)
            sheet.freeze_panes(1, 1)
            sheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
            for i, title in enumerate(frame):
                width = {"Bình luận": 80, "Tiêu đề": 42, "Mô hình": 25}.get(title, 23)
                is_score = title in {
                    "Macro-F1 Validation", "Accuracy", "Precision macro", "Recall macro", "Macro-F1"
                }
                style = percent if is_score or title.startswith("Tỷ lệ ") else None
                sheet.set_column(i, i, width, style)
    return output.getvalue()


class Handler(tornado.web.RequestHandler):
    def set_default_headers(self):
        self.set_header("Cache-Control", "no-store")
        self.set_header("X-Content-Type-Options", "nosniff")
        self.set_header("X-Frame-Options", "DENY")
        self.set_header("Referrer-Policy", "no-referrer")

    def prepare(self):
        if self.request.host_name not in ("127.0.0.1", "localhost"):
            raise tornado.web.HTTPError(403)
        if self.request.method == "POST" and self.request.headers.get("X-NLP") != "1":
            raise tornado.web.HTTPError(403)

    @property
    def jobs(self):
        now = time.monotonic()
        jobs = self.settings["jobs"]
        for key_id, job in list(jobs.items()):
            if job["state"] != "running" and now - job["time"] > 3600:
                del jobs[key_id]
        return jobs


class Home(Handler):
    def get(self):
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.finish((APP_DIR / "index.html").read_bytes())


class Sample(Handler):
    def get(self):
        self.set_header("Content-Type", "text/csv; charset=utf-8")
        self.set_header("Content-Disposition", 'attachment; filename="test.csv"')
        self.finish(TEST_FILE.read_bytes())


async def run_job(settings, job, payload):
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(
            settings["worker"], settings["lab"].analyze, payload, job
        )
        job.update(state="ready", result=result)
    except ValueError as exc:
        job.update(state="error", message=str(exc)[:300])
    except Exception:
        logging.exception("Lỗi khi phân tích dữ liệu")
        job.update(
            state="error",
            message="Chưa thể tạo dự đoán. Kiểm tra tệp mô hình và bộ mã hóa XLM-T trên máy."
        )
    finally:
        job["time"] = time.monotonic()


class Evaluate(Handler):
    def post(self):
        mode = self.get_body_argument("mode", "upload")
        payload = {"mode": mode}
        if mode == "single":
            payload["text"] = self.get_body_argument("text", "")
            payload["topic"] = self.get_body_argument("topic", "")
        elif mode == "article":
            payload["url"] = self.get_body_argument("url", "")
        elif mode == "upload":
            items = self.request.files.get("file", [])
            if len(items) != 1:
                self.set_status(400)
                self.finish({"message": "Hãy chọn một tệp CSV hoặc Excel."})
                return
            payload.update(filename=items[0].filename, content=items[0].body)
        elif mode != "demo":
            raise tornado.web.HTTPError(400)

        jobs = self.jobs
        if sum(j["state"] == "running" for j in jobs.values()) >= 3:
            self.set_status(429)
            self.finish({"message": "Đang xử lý các lượt chạy trước. Hãy thử lại sau."})
            return
        while len(jobs) >= 8:
            del jobs[next(k for k, job in jobs.items() if job["state"] != "running")]
        uid = secrets.token_hex(16)
        jobs[uid] = {"state": "running", "progress": [0, 0], "time": time.monotonic()}
        tornado.ioloop.IOLoop.current().spawn_callback(run_job, self.settings, jobs[uid], payload)
        self.finish({"id": uid})


class Status(Handler):
    def get(self, uid):
        job = self.jobs.get(uid)
        if not job:
            self.set_status(404)
            self.finish({"message": "Lượt chạy đã hết hạn. Hãy chạy lại."})
            return
        self.finish(job)


class Export(Handler):
    async def get(self, uid):
        job = self.jobs.get(uid)
        if not job or job["state"] != "ready":
            self.set_status(404)
            self.finish("Lượt chạy đã hết hạn. Vui lòng chạy lại.")
            return
        data = await asyncio.to_thread(export_excel, job["result"])
        self.set_header(
            "Content-Type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        filename = "cam_xuc_bai_bao" if "article" in job["result"] else "ket_qua_cam_xuc"
        self.set_header("Content-Disposition", f'attachment; filename="{filename}.xlsx"')
        self.finish(data)


def main():
    parser = argparse.ArgumentParser(description="Đánh giá mô hình phân loại cảm xúc VnExpress")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    address = f"http://127.0.0.1:{args.port}/"

    routes = [
        (r"/", Home),
        (r"/test.csv", Sample),
        (r"/api/evaluate", Evaluate),
        (r"/api/status/([a-f0-9]{32})", Status),
        (r"/export/([a-f0-9]{32})", Export),
    ]
    # Một luồng chạy cả bốn mô hình. Tệp tải lên chỉ được xử lý trong bộ nhớ.
    with ThreadPoolExecutor(max_workers=1) as worker:
        app = tornado.web.Application(routes, jobs={}, worker=worker, lab=Lab())
        try:
            app.listen(args.port, address="127.0.0.1", max_body_size=MAX_BYTES + 65536)
        except OSError:
            print("Cổng đang bận. Hãy mở ứng dụng đã chạy hoặc đổi --port.", flush=True)
            return
        print(f"Đang chạy tại {address} (Ctrl+C để dừng)", flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        try:
            tornado.ioloop.IOLoop.current().start()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
