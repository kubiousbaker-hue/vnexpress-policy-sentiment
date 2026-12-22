"""Làm sạch và tách từ bình luận tiếng Việt, dùng chung cho huấn luyện và ứng dụng."""
import re
import unicodedata

from underthesea import word_tokenize

TEENCODE = {
    "ko": "không", "k": "không", "kg": "không", "khg": "không", "hok": "không", "o": "không",
    "đc": "được", "dc": "được", "ng": "người", "ngta": "người ta", "mn": "mọi người", "mh": "mình",
    "nhìu": "nhiều", "nhiu": "nhiều", "bn": "bao nhiêu", "bít": "biết", "hỉu": "hiểu", "rùi": "rồi", "r": "rồi",
    "pải": "phải", "fai": "phải", "nầy": "này", "zậy": "vậy", "ak": "à", "j": "gì", "cx": "cũng", "vs": "với",
    "trc": "trước", "trg": "trường", "tgian": "thời gian", "bgio": "bây giờ", "ntn": "như thế nào",
    "đho": "đồng hồ", "dky": "đăng ký", "ae": "anh em", "vd": "ví dụ", "tks": "cảm ơn", "thanks": "cảm ơn",
}
ABBREVIATIONS = {
    "bệnh k": "bệnh ung thư", "ut": "ung thư", "bv": "bệnh viện", "mang bs": "mang biển số", "bs": "bác sĩ",
    "yt": "y tế", "bh": "bảo hiểm", "bhyt": "bảo hiểm y tế", "bhxh": "bảo hiểm xã hội", "bhsk": "bảo hiểm sức khỏe",
    "kcb": "khám chữa bệnh", "noxh": "nhà ở xã hội", "nơxh": "nhà ở xã hội", "bđs": "bất động sản",
    "bds": "bất động sản", "cđt": "chủ đầu tư", "cdt": "chủ đầu tư", "ndt": "nhà đầu tư", "kdt": "khu đô thị",
    "bql": "ban quản lý", "bqt": "ban quản trị", "hđmb": "hợp đồng mua bán", "hđ": "hợp đồng", "hd": "hợp đồng",
    "đk": "điều kiện", "qh": "quốc hội", "cq": "cơ quan", "cqql": "cơ quan quản lý", "cqcn": "cơ quan chức năng",
    "hc": "hành chính", "cb": "cán bộ", "cbnv": "cán bộ nhân viên", "cbccvc": "cán bộ công chức viên chức",
    "nv": "nhân viên", "nlđ": "người lao động", "ns": "ngân sách", "nnt": "người nộp thuế", "mst": "mã số thuế",
    "tncn": "thu nhập cá nhân", "tndn": "thu nhập doanh nghiệp", "hkd": "hộ kinh doanh", "kd": "kinh doanh",
    "dn": "doanh nghiệp", "cty": "công ty", "c.ty": "công ty", "sx": "sản xuất", "sp": "sản phẩm",
    "dv": "dịch vụ", "dvu": "dịch vụ", "kq": "kết quả", "xs": "xổ số", "xskt": "xổ số kiến thiết",
    "hq": "hải quan", "xc": "xuất cảnh", "cccd": "căn cước công dân", "gplx": "giấy phép lái xe",
    "csgt": "cảnh sát giao thông", "gt": "giao thông", "tngt": "tai nạn giao thông", "gd": "giáo dục",
    "gd đt": "giáo dục đào tạo", "bgdđt": "bộ giáo dục đào tạo", "gđ": "gia đình", "hs": "học sinh",
    "sv": "sinh viên", "gv": "giáo viên", "gvcn": "giáo viên chủ nhiệm", "sgk": "sách giáo khoa", "đh": "đại học",
    "cntt": "công nghệ thông tin", "mxh": "mạng xã hội", "xh": "xã hội", "asxh": "an sinh xã hội",
    "vn": "việt nam", "tq": "trung quốc", "hn": "hà nội", "sg": "sài gòn", "lt": "long thành", "tp": "thành phố",
    "hcm": "hồ chí minh", "tphcm": "thành phố hồ chí minh",
}
SPELLING = {
    "chổ": "chỗ", "đở": "đỡ", "trể": "trễ", "chẳn": "chẵn", "vĩa": "vỉa", "chẳng lẻ": "chẳng lẽ", "nghành": "ngành",
    "qúa": "quá", "khỏan": "khoản", "đươc": "được", "đuợc": "được", "trươc": "trước", "luợng": "lượng",
    "nguòi": "người", "nguoi": "người", "nhieu": "nhiều", "co thể": "có thể", "dich vụ": "dịch vụ",
    "sỹ": "sĩ", "lí": "lý", "kì": "kỳ", "kĩ": "kỹ", "kí": "ký", "tỉ": "tỷ", "qui": "quy", "hi vọng": "hy vọng",
}
NEGATIONS = {"không", "chẳng", "chả", "chưa", "đừng"}

REPLACEMENTS = {**TEENCODE, **ABBREVIATIONS, **SPELLING}
TONES = dict(zip("oà oá oả oã oạ oè oé oẻ oẽ oẹ uỳ uý uỷ uỹ uỵ".split(),
                 "òa óa ỏa õa ọa òe óe ỏe õe ọe ùy úy ủy ũy ụy".split()))


def word_pattern(words) -> re.Pattern:
    return re.compile(r"(?<![\w:/])(" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r")(?!\w)")


_replacements = word_pattern(REPLACEMENTS)
_tones = re.compile(r"(?<!q)(" + "|".join(TONES) + r")(?!\w)")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[:=]['-]?[)D3]+|\bxD+\b", " mặt cười ", text)
    text = re.sub(r"[:=]['-]?\(+", " mặt buồn ", text)
    text = text.replace(":VN:", " việt nam ").lower()
    text = re.sub(r"z{2,}", "z", re.sub(r"([aeiouy])\1{2,}", r"\1", text))
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    text = re.sub(r"(?<=\d)\s*tr(?!\w)", " triệu", re.sub(r"(?<=\d)k(?!\w)", " nghìn", text))
    text = re.sub(r"(?<!\w)tp\.\s*(?=\w)", "tp ", text)
    text = _tones.sub(lambda m: TONES[m.group(1)], text)
    text = _replacements.sub(lambda m: REPLACEMENTS[m.group(1)], text)
    text = re.sub(r"(?<=[^\W\d_]{2})([.,!?;])(?=[^\W\d_])", r"\1 ", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess(text: str) -> str:
    tokens = word_tokenize(normalize(text), format="text")
    return re.sub(r"([!?.,])_", r"\1 ", tokens)
