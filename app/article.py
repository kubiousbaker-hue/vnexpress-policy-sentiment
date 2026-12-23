"""Đọc ý kiến công khai của một bài VnExpress. Không đăng nhập hoặc lưu hồ sơ người dùng."""
import gzip
import io
import json
import re
import time
import unicodedata
import zlib
from html.parser import HTMLParser
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_API = "https://usi-saas.vnexpress.net/index/"
_PATH = re.compile(r"/(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+-([0-9]{5,10})(?:-p[0-9]+)?\.html")
_HOSTS = {"vnexpress.net", "www.vnexpress.net", "m.vnexpress.net", "video.vnexpress.net"}
_MAX_BYTES = 5_000_000
_PAGE_LIMIT = 100
_TIME_LIMIT = 90
_INTERVAL = 0.35


class CollectorError(ValueError):
    """Thông báo ngắn bằng tiếng Việt có thể hiện trực tiếp trong ứng dụng."""


def parse_url(url):
    """Chỉ cho phép URL bài viết, chuyển thành HTTPS, bỏ truy vấn và phân đoạn."""
    message = "Hãy dán liên kết bài báo VnExpress có mã bài và đuôi .html."
    if not isinstance(url, str) or not 0 < len(url) <= 4096:
        raise CollectorError(message)
    url = url.strip()
    if url.count("://") > 1 or any(c.isspace() or ord(c) < 32 for c in url) or "\\" in url:
        raise CollectorError(message)
    try:
        u = urlsplit(url if "://" in url else "https://" + url)
    except ValueError as exc:
        raise CollectorError(message) from exc
    host = u.netloc.lower()
    if u.scheme not in ("http", "https") or host not in _HOSTS or not _PATH.fullmatch(u.path):
        raise CollectorError(message)
    if host in ("www.vnexpress.net", "m.vnexpress.net"):
        host = "vnexpress.net"
    return "https://" + host + u.path


def _article_id(url):
    return _PATH.fullmatch(urlsplit(url).path).group(1)


class _NoRedirect(HTTPRedirectHandler):
    """Mọi chuyển hướng phải qua kiểm tra trước khi gửi yêu cầu tiếp theo."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _Source:
    def __init__(self, url):
        self.url = url
        self.deadline = time.monotonic() + _TIME_LIMIT
        self.remaining = 32 * 1024 * 1024
        self.opener = build_opener(_NoRedirect())

    def _timeout(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise CollectorError("Đã hết thời gian chờ tải bình luận từ VnExpress.")
        return min(10, remaining)

    def _body(self, response):
        maximum = min(self.remaining, _MAX_BYTES)
        size = _count(response.headers.get("Content-Length"))
        if size is not None and size > maximum:
            raise CollectorError("Dữ liệu từ VnExpress vượt quá giới hạn tải.")
        raw = bytearray()
        while len(raw) <= maximum:
            self._timeout()
            chunk = response.read1(min(65536, maximum + 1 - len(raw)))
            if not chunk:
                break
            raw.extend(chunk)
        if size is not None and size != len(raw):
            raise CollectorError("Không tải được đầy đủ dữ liệu từ VnExpress.")
        encoding = response.headers.get("Content-Encoding", "").lower()
        transferred = len(raw)
        if transferred <= maximum and encoding == "gzip":
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as compressed:
                raw = compressed.read(maximum + 1)
        elif encoding not in ("", "identity"):
            raise CollectorError("VnExpress trả về định dạng nén không được hỗ trợ.")
        self.remaining -= max(transferred, len(raw))
        if self.remaining < 0 or len(raw) > maximum:
            raise CollectorError("Dữ liệu từ VnExpress vượt quá giới hạn tải.")
        return raw.decode("utf-8-sig")

    def read(self, api_url=None):
        url = api_url or self.url
        for step in range(4):
            headers = {
                "User-Agent": "VnExpressSentimentClassProject/1.0",
                "Accept": "application/json" if api_url else "text/html",
                "Accept-Encoding": "gzip",
            }
            try:
                request = Request(url, headers=headers)
                with self.opener.open(request, timeout=self._timeout()) as response:
                    return self._body(response)
            except HTTPError as exc:
                status = exc.code
                location = exc.headers.get("Location")
                exc.close()
                if status in (301, 302, 303, 307, 308):
                    if api_url or not location or step >= 3:
                        raise CollectorError("VnExpress chuyển hướng ngoài phạm vi cho phép.")
                    try:
                        redirect = urljoin(url, location)
                        if urlsplit(redirect).scheme != "https":
                            raise ValueError
                        url = parse_url(redirect)
                    except ValueError as error:
                        raise CollectorError("VnExpress chuyển sang liên kết không hợp lệ.") from error
                    if _article_id(url) != _article_id(self.url):
                        raise CollectorError("VnExpress chuyển sang một bài khác. Hãy kiểm tra link.")
                    self.url = url
                    continue
                if status in (401, 403, 429):
                    raise CollectorError(
                        f"VnExpress đang giới hạn truy cập (HTTP {status}). Vui lòng thử lại sau."
                    ) from exc
                if status == 404:
                    raise CollectorError("Không tìm thấy trang. Hãy kiểm tra liên kết VnExpress.") from exc
                raise CollectorError(f"VnExpress trả về lỗi HTTP {status}. Hãy thử lại sau.") from exc
            except (URLError, HTTPException, OSError, EOFError, UnicodeError, zlib.error) as exc:
                raise CollectorError(
                    "Không thể tải dữ liệu từ VnExpress. Hãy kiểm tra kết nối mạng và thử lại."
                ) from exc


class _Article(HTMLParser):
    """Lấy định danh từ đúng hộp ý kiến, không dùng ID của tin liên quan."""

    def __init__(self):
        super().__init__()
        self.meta, self.box = {}, {}
        self.has_box = False

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "meta":
            self.meta[attr.get("property") or attr.get("name")] = attr.get("content") or ""
        if attr.get("id") == "box_comment_vne":
            self.has_box = True
            try:
                config = json.loads(attr.get("data-component-input") or "{}")
            except (ValueError, RecursionError):
                return
            if isinstance(config, dict):
                self.box = config

    def details(self, url):
        expected = _article_id(url)
        if not self.has_box:
            raise CollectorError("Trang này không hiển thị hộp bình luận công khai hoặc có bố cục chưa được hỗ trợ.")
        article = str(self.box.get("article_id") or self.meta.get("tt_article_id", ""))
        site = str(self.box.get("site_id") or self.meta.get("tt_site_id", ""))
        kind = str(self.box.get("article_type") or "1")
        if self.meta.get("tt_article_id", expected) != expected:
            raise CollectorError("Mã bài báo trong trang khác với liên kết đã dán.")
        if article != expected or not re.fullmatch(r"[0-9]{1,10}", site) or not re.fullmatch(r"[0-9]{1,4}", kind):
            raise CollectorError("Không xác định được đúng mã bài hoặc chuyên mục. Hãy kiểm tra đường dẫn.")
        title = self.meta.get("og:title") or f"Bài viết {article}"
        return title.strip(), {"siteid": site, "objectid": article, "objecttype": kind}


class _PlainText(HTMLParser):
    """Bỏ định danh được hệ thống chèn vào đầu phản hồi và các thẻ trình bày."""

    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = ""
        self.mention = False

    def handle_starttag(self, tag, attrs):
        if self.hidden:
            return
        attr = dict(attrs)
        if "reply_name" in (attr.get("class") or "").split():
            self.mention = True
            self.hidden = tag
        elif tag in ("script", "style"):
            self.hidden = tag
        elif tag in ("br", "p", "div"):
            self.parts.append(" ")
        elif tag == "img" and attr.get("alt"):
            self.parts.append(" " + attr["alt"] + " ")

    def handle_endtag(self, tag):
        if self.hidden == tag:
            self.hidden = ""

    def handle_data(self, text):
        if not self.hidden:
            self.parts.append(text)

    def extract(self, content):
        self.feed(content)
        self.close()
        text = unicodedata.normalize("NFC", " ".join("".join(self.parts).split()))
        return text.removeprefix(":").lstrip() if self.mention else text


def _count(value):
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,12}", value):
        return int(value)
    return None


def _page(params, start, source, parent=""):
    method = "getreplay" if parent else "get"  # Chính tả của đường dẫn do trang báo sử dụng.
    # Một số luồng lặp lại trang đầu khi dùng offset cho phản hồi.
    query = {**params, "sort_by": "time", "offset": start, "limit": 48 if parent else 24}
    if parent:
        query["id"] = parent
    raw = source.read(_API + method + "?" + urlencode(query))
    try:
        response = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise CollectorError("Dịch vụ bình luận không trả về dữ liệu JSON hợp lệ.") from exc
    if not isinstance(response, dict) or response.get("error") not in (0, "0"):
        raise CollectorError("VnExpress không trả về danh sách bình luận cho yêu cầu này.")
    data = response.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise CollectorError("Không nhận diện được cấu trúc dữ liệu bình luận.")
    if parent and str(data.get("parent_id", parent)) != parent:
        raise CollectorError("Phản hồi không khớp với bình luận gốc.")
    return data


def fetch_article(url, progress=None, limit=500):
    """Đọc bình luận công khai của đúng một bài, gồm cả các phản hồi lấy được."""
    if type(limit) is not int or limit < 1:
        raise CollectorError("Giới hạn số bình luận phải là số nguyên dương.")
    source = _Source(parse_url(url))
    article = _Article()
    article.feed(source.read())
    article.close()
    title, params = article.details(source.url)
    records = {}
    threads = {}
    replies_seen = {}
    warnings = []
    invalid = pages = 0
    total = None
    roots = 0

    def notify():
        if progress is not None:
            target = min(limit, total or max(len(records), roots, 1))
            progress(len(records), max(len(records), target))

    def remember(item, parent=""):
        nonlocal invalid
        if len(records) >= limit:
            return
        if (not isinstance(item, dict) or not _count(item.get("comment_id"))
                or str(item.get("article_id", params["objectid"])) != params["objectid"]
                or (parent and str(item.get("parent_id", parent)) != parent)):
            invalid += 1
            return
        cid = str(item["comment_id"])
        if cid in records:
            return
        raw = item.get("content")
        text = _PlainText().extract(raw) if isinstance(raw, str) else ""
        if text:
            records[cid] = {"comment_id": cid, "comment": text}
            if parent:
                replies_seen[parent] = replies_seen.get(parent, 0) + 1
        else:
            invalid += 1
        if parent:
            return
        replies = item.get("replys")
        if isinstance(replies, dict):
            expected = _count(replies.get("total")) or 0
            if expected:
                threads[cid] = expected
            embedded = replies.get("items")
            if isinstance(embedded, list):
                for child in embedded:
                    remember(child, cid)

    def load_pages(parent="", expected=None):
        nonlocal total, pages, roots
        offset = 0
        seen = set()
        while len(records) < limit and (expected is None or offset < expected):
            if pages >= _PAGE_LIMIT:
                raise CollectorError(f"Đã đạt giới hạn {_PAGE_LIMIT} trang bình luận mỗi lượt.")
            if pages:
                time.sleep(_INTERVAL)
            data = _page(params, offset, source, parent)
            pages += 1
            if not parent:
                expected = _count(data.get("total"))
                if expected is None:
                    raise CollectorError("Thiếu số lượng bình luận gốc trong dữ liệu trả về.")
                if offset == 0:
                    roots = expected
                    total = _count(data.get("totalitem"))
                    pins = data.get("items_pin")
                    if isinstance(pins, list):
                        for item in pins:
                            remember(item)
            items = data["items"]
            if not items:
                if offset < expected:
                    warnings.append("Một trang bình luận trống trước khi tải đủ số lượng công bố.")
                break
            ids = {str(x.get("comment_id")) for x in items if isinstance(x, dict)}
            if not ids - seen:
                warnings.append("Một trang bị lặp. Đã dừng phân trang ở luồng đó để tránh đếm trùng.")
                break
            seen.update(ids)
            for item in items:
                remember(item, parent)
            offset += len(items)
            notify()

    try:
        load_pages()
        for parent, count in threads.items():
            if len(records) >= limit:
                break
            if replies_seen.get(parent, 0) < count:
                load_pages(parent, count)
    except CollectorError as exc:
        if not records:
            raise
        warnings.append(f"Chỉ tải được một phần. {exc}")

    if not records:
        if total == 0 and not warnings and not invalid:
            raise CollectorError("Bài báo này chưa có bình luận công khai.")
        raise CollectorError("Không nhận được bình luận hợp lệ từ bài báo. Hãy thử lại sau.")
    if invalid:
        warnings.append(f"Đã bỏ qua {invalid} lượt dữ liệu trống hoặc không hợp lệ.")
    if total is None:
        total = max(len(records), roots + sum(threads.values()))
    if len(records) == limit and total > limit:
        warnings.append(f"Đã dừng ở giới hạn {limit} trong số {total} bình luận công khai.")
    elif len(records) != total:
        warnings.append(f"Đã tải {len(records)} bình luận hợp lệ. Số VnExpress hiển thị là {total}.")
    elif any(replies_seen.get(cid, 0) < n for cid, n in threads.items()):
        warnings.append("Có phản hồi chưa tải được trong một số luồng bình luận.")

    return {
        "title": title,
        "url": source.url,
        "article_id": params["objectid"],
        "comments": list(records.values()),
        "warnings": list(dict.fromkeys(warnings)),
        "total": total,
    }
