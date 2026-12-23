"""Dự đoán cảm xúc với bốn mô hình đã huấn luyện trong notebook 05 và 06."""

import re
import unicodedata
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import softmax


# Giữ cùng quy tắc chuẩn hóa và tách từ với notebook 02b.
def clean_unicode(text):
    if not isinstance(text, str):
        raise TypeError("Văn bản phải là chuỗi")
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\ufeff\u2060]", "", text).replace("\u200b", " ")
    return " ".join(text.split())


def mask_url(match):
    link = match.group()
    end = len(link.rstrip(".,!?;:)]"))
    return " URL" + link[end:] + " "  # Giữ dấu câu sau đường dẫn.


def replace_symbols(text):
    text = re.sub(r"(?:https?://|www\.)[^\s<>]+", mask_url, text, flags=re.I)
    text = text.replace(":VN:", " Việt Nam ")
    smile = r"(?<!\d)[:=]['-]?(?:\)+|D+\b|3(?!\d))|\bxD+\b|\^_\^"
    text = re.sub(smile, " mặt cười ", text)
    text = re.sub(r"(?<!\d)[:=]['-]?\(+", " mặt buồn ", text)
    return re.sub(r"(?<!\d):[oO]\b", " mặt ngạc nhiên ", text)


def normalize_numbers(text):
    text = re.sub(r"\b(\d+)tr(\d)\b", r"\1,\2 triệu", text, flags=re.I)  # 2tr7
    text = re.sub(r"(?<=\d)\s*tr\b", " triệu", text, flags=re.I)        # 10tr
    text = re.sub(r"(?<=\d)k\b", " nghìn", text, flags=re.I)             # 500k
    text = re.sub(r"(?<=\d)(?:đ|vn[dđ])\b", " đồng", text, flags=re.I)
    text = re.sub(r"(?<=\d)(?=(?:km|kg|tỷ|năm|vé|nơi)\b)", " ", text, flags=re.I)
    return re.sub(r"\b(ảnh hưởng|số lượng) 0 nhỏ\b", r"\1 không nhỏ", text, flags=re.I)


COMMON = {
    # Cách viết thường gặp
    "ko": "không", "hok": "không", "đc": "được", "dc": "được", "ng": "người", "trc": "trước",
    "vd": "ví dụ", "ntn": "như thế nào", "ae": "anh em", "cty": "công ty", "c.ty": "công ty",
    # Địa danh và nhà ở
    "vn": "Việt Nam", "tp": "thành phố", "tphcm": "thành phố Hồ Chí Minh",
    "hcm": "Hồ Chí Minh", "hn": "Hà Nội", "xh": "xã hội", "noxh": "nhà ở xã hội",
    "nơxh": "nhà ở xã hội", "bđs": "bất động sản", "bds": "bất động sản",
    "cđt": "chủ đầu tư", "cdt": "chủ đầu tư", "hđmb": "hợp đồng mua bán",
    # Kinh tế, y tế và giáo dục
    "dn": "doanh nghiệp", "kd": "kinh doanh", "nlđ": "người lao động",
    "nnt": "người nộp thuế", "bh": "bảo hiểm", "bhyt": "bảo hiểm y tế",
    "bhxh": "bảo hiểm xã hội", "bv": "bệnh viện", "gv": "giáo viên", "sgk": "sách giáo khoa",
    "đh": "đại học", "csgt": "cảnh sát giao thông",
    # Lỗi chính tả và viết tắt
    "khg": "không", "ủn hộ": "ủng hộ", "hổ trợ": "hỗ trợ", "chẳng bít": "chẳng biết",
    "đươc": "được", "đuợc": "được", "m.bay": "máy bay", "nghành": "ngành", "nhìu": "nhiều",
    "rùi": "rồi", "pải": "phải", "ngta": "người ta", "dky": "đăng ký",
    # Cơ quan và chính sách
    "cqql": "cơ quan quản lý", "cccd": "căn cước công dân", "ubnd": "ủy ban nhân dân",
    "mst": "mã số thuế", "tncn": "thu nhập cá nhân", "tndn": "thu nhập doanh nghiệp",
    "pccc": "phòng cháy chữa cháy", "antt": "an ninh trật tự", "gplx": "giấy phép lái xe",
    "tngt": "tai nạn giao thông", "asxh": "an sinh xã hội", "thpt": "trung học phổ thông",
    "thcs": "trung học cơ sở",
}


BY_TOPIC = {
    "Giáo dục": {
        "hs": "học sinh", "ph": "phụ huynh", "trg": "trường", "gd": "giáo dục",
        "gvcn": "giáo viên chủ nhiệm", "khtn": "khoa học tự nhiên", "khxh": "khoa học xã hội",
    },
    "Nhà ở - Đất đai": {"no xh": "nhà ở xã hội", "bql": "ban quản lý", "bqt": "ban quản trị"},
    "Thuế - Tài chính": {"hkd": "hộ kinh doanh", "xskt": "xổ số kiến thiết"},
    "Y tế": {"bs": "bác sĩ", "kcb": "khám chữa bệnh", "bhsk": "bảo hiểm sức khỏe"},
}


def resolve_context(text, group):
    text = re.sub(r"\bAI\b", "trí tuệ nhân tạo", text)
    text = re.sub(r"\bbệnh k\b", "bệnh ung thư", text, flags=re.I)
    text = re.sub(r"\bTP\.\s*(?=\w)", "TP ", text, flags=re.I)
    text = re.sub(r"\bnộp hs\b", "nộp hồ sơ", text, flags=re.I)
    if "dịch vụ công" in text.lower():
        text = re.sub(r"\bhs\b", "hồ sơ", text, flags=re.I)
    if group == "Giáo dục":
        text = re.sub(r"\bTA\b", "tiếng Anh", text)
        text = re.sub(r"\bt[. ]anh\b", "tiếng Anh", text, flags=re.I)
        text = re.sub(r"\bGD ĐT\b", "giáo dục và đào tạo", text)
    if group == "Hạ tầng - Giao thông":
        text = re.sub(r"\bmang bs\b", "mang biển số", text, flags=re.I)

    # Chỉ mở rộng “đk” trong các cụm có đủ ngữ cảnh.
    pattern = r"\b(đủ|tạo|có) (?:đk|dk)\b(?= (?:học|để|mua|ký|kí|đc|dc|cho)\b)"
    text = re.sub(pattern, r"\1 điều kiện", text, flags=re.I)
    return re.sub(r"\btạm dk\b", "tạm được", text, flags=re.I)


# Tạo từ điển một lần cho mỗi chủ đề, ưu tiên cụm dài như “no xh” trước “xh”.
dictionaries = {}
patterns = {}
for group in ("", *BY_TOPIC):
    words = COMMON.copy()
    words.update(BY_TOPIC.get(group, {}))
    dictionaries[group] = words
    terms = sorted(words, key=len, reverse=True)
    choices = "|".join(re.escape(term) for term in terms)
    patterns[group] = re.compile(r"\b(" + choices + r")\b", re.I)


def replace_k(match):
    before = match.string[: match.start()].rstrip()
    if before[-1:].isdigit() or before.lower().endswith("bệnh viện"):
        return match.group()
    return "không"


def normalize_words(text, group):
    text = resolve_context(text, group)
    if group not in dictionaries:
        group = ""

    def replace_word(match):
        word = match.group()
        full = dictionaries[group][word.lower()]
        if match.start() == 0 and word[0].isupper():
            return full[0].upper() + full[1:]
        return full

    text = patterns[group].sub(replace_word, text)
    text = re.sub(r"\b(k|kg)\b", replace_k, text, flags=re.I)
    text = re.sub(r"\s+([,;:!?])", r"\1", text)
    text = re.sub(r"([,;!?])(?=[^\W\d_])", r"\1 ", text)
    return " ".join(text.split())


def normalize_text(text, group):
    text = clean_unicode(text)
    text = replace_symbols(text)
    text = normalize_numbers(text)
    return normalize_words(text, group)


# Dấu ngoặc bao quanh cả mẫu giúp split giữ lại phần số liệu đã khớp.
PROTECTED = re.compile(
    r"(?<!\w)("
    r"\d+/\d{4}/[a-zđ]+\d*"     # Mã văn bản, ví dụ 108/2025/QH15
    r"|\d{1,2}[:h]\d{2}"        # Giờ, ví dụ 7:30
    r"|\dk\d{2}"                # Năm sinh viết tắt, ví dụ 2k12
    r"|\d+(?:[./,:÷–-]\d+)*%"   # Tỷ lệ, ví dụ 4.5%
    r"|\d+(?:[./,÷–-]\d+)+"     # Ngày, số thập phân, khoảng số
    r")(?!\w)",
    re.I,
)
BAD_JOIN = r"(?<![^\W_])_|_(?![^\W_])"  # Gạch dưới nằm cạnh dấu câu hoặc khoảng trắng.


def segment(text):
    from underthesea import word_tokenize

    parts = []
    for part in PROTECTED.split(text):
        if not part.strip():
            continue
        if PROTECTED.fullmatch(part):
            parts.append(part.lower())
            continue

        words = word_tokenize(part.lower(), format="text")
        words = words.replace("ngân_hàng_không", "ngân_hàng không")
        parts.append(re.sub(BAD_JOIN, " ", words))

    return " ".join(" ".join(parts).split())


# Mã kiểm tra của (mã bình luận, hai cột văn bản) và X theo thứ tự 04.
# Nếu tệp tham chiếu hoặc đặc trưng đổi, tính lại từ đầu cho dữ liệu nhận được.
FROZEN_ID = "c2af6c853e357481de1ed22ac7df0249"


def frozen_features(project, features):
    path = project / "data" / "comments_clean.csv"
    fields = ["comment_id", "text_normalized", "text_clean"]
    if not path.is_file():
        return {}, None
    try:
        ref = pd.read_csv(path, usecols=fields, dtype=str, keep_default_na=False)
        ref = ref.set_index("comment_id", verify_integrity=True)
        parts = [features[name] for name in ("train", "val", "test")]
        ids = np.concatenate([part["comment_id"] for part in parts])
        texts = ref.loc[ids, fields[1:]].reset_index()
        matrix = vstack([part["X"] for part in parts], format="csr")
    except (KeyError, ValueError, OSError):
        return {}, None

    if joblib.hash((texts.values.tolist(), matrix)) != FROZEN_ID:
        return {}, None
    lookup = {
        row.text_normalized: (row.text_clean, row.Index) for row in texts.itertuples()
    }
    return lookup, matrix


class SentimentEngine:
    """Nạp ba tệp Joblib của dự án, chỉ đọc các cột văn bản từ dữ liệu đầu vào."""

    def __init__(self, project: Path):
        project = Path(project)
        # Bản Windows cũ đặt các tệp Joblib ngay trong thư mục đóng gói.
        model_dir = project / "models" if (project / "models").is_dir() else project
        features = joblib.load(model_dir / "dac_trung_tfidf.joblib")
        ml = joblib.load(model_dir / "mo_hinh_ml.joblib")
        mlp = joblib.load(model_dir / "mo_hinh_mlp.joblib")

        if features["sklearn_version"] != sklearn.__version__:
            raise ValueError("Phiên bản scikit-learn khác với phiên bản tạo đặc trưng.")
        self.labels = list(features["labels"])
        self.feature_count = len(features["feature_names"])
        self._vectorizer = features["vectorizer"]

        # Cùng phép kiểm tra phiên bản dữ liệu huấn luyện với notebook 05 và 06.
        data_id = joblib.hash(
            (features["train"], features["val"], self.labels, self._vectorizer)
        )
        for bundle in (ml, mlp):
            if bundle["data_id"] != data_id or bundle["labels"] != self.labels:
                raise ValueError("Ba tệp Joblib không cùng bộ dữ liệu hoặc thứ tự nhãn.")

        self._models = {**ml["models"], **mlp["models"]}
        scores = {**ml["val_scores"], **mlp["val_scores"]}
        if len(self._models) != 4 or self._models.keys() != scores.keys():
            raise ValueError("Cần đủ bốn mô hình và điểm Validation tương ứng.")
        for name, model in self._models.items():
            if model.n_features_in_ != self.feature_count or not np.array_equal(
                model.classes_, np.arange(len(self.labels))
            ):
                raise ValueError(f"Sai số cột đặc trưng hoặc thứ tự lớp của {name}.")
        self.val_scores = {name: float(score) for name, score in scores.items()}
        self.best_name = max(self.val_scores, key=self.val_scores.get)

        self._signals = [
            re.compile(rf"(?<!\S)(?:{pattern})(?!\S)")
            for pattern in features["signals"].values()
        ]
        self._signal_weight = features["signal_weight"]
        self._xlm_weight = features["xlm_weight"]
        self._repo = features["xlm_model"]
        self._revision = features["revision"]
        self._xlm = None
        self.mlp_probabilities = None
        self._load_lock = Lock()
        self._lookup, self._frozen = frozen_features(project, features)

    def _load_xlm(self):
        """Chỉ nạp XLM-T khi có câu mới. Dùng bản ONNX cục bộ của notebook 04."""
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def cached_file(filename):
            try:
                return hf_hub_download(
                    repo_id=self._repo,
                    filename=filename,
                    revision=self._revision,
                    token=False,
                    local_files_only=True,
                )
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"Thiếu {filename} của XLM-T. Hãy chạy notebook 04 để tải mô hình."
                ) from exc

        tokenizer = Tokenizer.from_file(cached_file("tokenizer.json"))
        tokenizer.enable_truncation(max_length=512)
        tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.log_severity_level = 3
        session = ort.InferenceSession(
            cached_file("onnx/model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        return tokenizer, session

    def _transform(self, normalized, clean):
        with self._load_lock:
            if self._xlm is None:
                self._xlm = self._load_xlm()
        tokenizer, session = self._xlm
        ids = np.array([tokenizer.encode(normalized).ids], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        scores = softmax(session.run(None, inputs)[0][0]).astype(np.float32)
        flags = np.array([bool(rule.search(clean)) for rule in self._signals], dtype=np.float32)
        return hstack(
            [
                self._vectorizer.transform([clean]),
                csr_matrix(self._signal_weight * flags),
                csr_matrix(self._xlm_weight * scores),
            ],
            format="csr",
            dtype=np.float32,
        )

    def _row(self, comment, topic, normalized, clean):
        # Khi có câu gốc, bỏ qua mọi cột xử lý sẵn có thể đã lỗi thời.
        if comment:
            normalized = normalize_text(comment, topic)
            clean = ""
        elif not normalized or not clean:
            raise ValueError("Thiếu bình luận hoặc thiếu một trong hai cột văn bản đã xử lý.")

        # Tách từ chỉ phụ thuộc câu đã chuẩn hóa. Không dùng mã bình luận để tra dự đoán.
        hit = self._lookup.get(normalized)
        if hit is not None and (not clean or clean == hit[0]):
            return self._frozen[hit[1]]
        clean = clean or segment(normalized)
        if not normalized or not clean:
            raise ValueError("Bình luận không còn nội dung sau khi chuẩn hóa.")
        return self._transform(normalized, clean)

    def predict(self, frame: pd.DataFrame, progress=None) -> dict[str, np.ndarray]:
        """Giữ đúng thứ tự dòng, dự đoán mới trên cùng ma trận đặc trưng."""
        self.mlp_probabilities = None
        total = len(frame)
        if not total:
            return {name: np.empty(0, dtype=np.int64) for name in self._models}

        fields = ["comment", "policy_group", "text_normalized", "text_clean"]
        values = frame.reindex(columns=fields).astype("string").fillna("")
        rows = []
        interval = max(1, total // 100)
        if progress is not None:
            progress(0, total)
        for i, row in enumerate(values.itertuples(index=False, name=None), start=1):
            rows.append(self._row(*(text.strip() for text in row)))
            if progress is not None and i < total and i % interval == 0:
                progress(i, total)

        matrix = vstack(rows, format="csr")
        predictions = {
            name: np.asarray(model.predict(matrix), dtype=np.int64)
            for name, model in self._models.items()
        }
        if total == 1:
            self.mlp_probabilities = self._models["MLP"].predict_proba(matrix)[0].tolist()
        if progress is not None:
            progress(total, total)
        return predictions
