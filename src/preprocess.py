"""Làm sạch và tách từ bình luận tiếng Việt, dùng chung cho huấn luyện và ứng dụng."""
import re
import unicodedata

from underthesea import word_tokenize

ABBREVIATIONS = {
    "bệnh k": "bệnh ung thư",
    "k": "không", "ko": "không", "kg": "không", "hok": "không",
    "đc": "được", "dc": "được", "ng": "người", "trc": "trước", "vd": "ví dụ",
    "ntn": "như thế nào", "ae": "anh em", "cty": "công ty", "c.ty": "công ty",
    "vn": "Việt Nam", "tp": "thành phố", "tphcm": "thành phố Hồ Chí Minh",
    "hcm": "Hồ Chí Minh", "hn": "Hà Nội", "xh": "xã hội",
    "noxh": "nhà ở xã hội", "nơxh": "nhà ở xã hội", "bđs": "bất động sản", "bds": "bất động sản",
    "cđt": "chủ đầu tư", "cdt": "chủ đầu tư", "hđmb": "hợp đồng mua bán",
    "dn": "doanh nghiệp", "kd": "kinh doanh", "nlđ": "người lao động", "nnt": "người nộp thuế",
    "bh": "bảo hiểm", "bhyt": "bảo hiểm y tế", "bhxh": "bảo hiểm xã hội", "bv": "bệnh viện",
    "hs": "học sinh", "gv": "giáo viên", "sgk": "sách giáo khoa", "đh": "đại học",
    "csgt": "cảnh sát giao thông",
}
NEGATIONS = {"không", "chẳng", "chả", "chưa", "đừng"}

_abbreviation = re.compile(
    r"(?<!\w)(" + "|".join(map(re.escape, sorted(ABBREVIATIONS, key=len, reverse=True))) + r")(?!\w)",
    flags=re.IGNORECASE,
)
_smile = re.compile(r"[:=]['-]?[)D3]+|\bxD+\b")
_sad = re.compile(r"[:=]['-]?\(+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.replace(":VN:", " Việt Nam ")
    text = _sad.sub(" mặt buồn ", _smile.sub(" mặt cười ", text))
    text = re.sub(r"\b(tp)\.\s*(?=\w)", r"\1 ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<=\d)\s*tr\b", " triệu", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<=\d)k\b", " nghìn", text, flags=re.IGNORECASE)
    text = _abbreviation.sub(lambda m: ABBREVIATIONS[m.group(1).lower()], text)
    text = re.sub(r"([aeiouyz])\1{2,}", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess(text: str) -> str:
    tokens = word_tokenize(normalize(text).lower(), format="text")
    return re.sub(r"([!?.,])_", r"\1 ", tokens)
