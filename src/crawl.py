"""Thu thập bình luận bài báo VnExpress qua API bình luận công khai."""
from __future__ import annotations

import argparse
import html
import random
import re
import time
import warnings
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

COMMENT_API = "https://usi-saas.vnexpress.net/index/get"
SEARCH_URL = "https://timkiem.vnexpress.net/?q={query}&page={page}"
ARTICLE_URL = re.compile(r"^https://vnexpress\.net/.+-(\d+)\.html$")
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Referer": "https://vnexpress.net/",
}
COLUMNS = [
    "comment_id", "article_id", "policy_group", "article_title", "article_date",
    "article_url", "is_reply", "comment", "likes",
]


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def pause(low: float = 0.5, high: float = 1.2) -> None:
    time.sleep(random.uniform(low, high))


def clean_html(raw: str | None) -> str:
    text = BeautifulSoup(html.unescape(raw or ""), "html.parser").get_text(" ")
    return re.sub(r"\s+", " ", text).strip()


def normalize_date(value: str) -> str:
    try:
        if value.isdigit():
            parsed = pd.to_datetime(int(value), unit="s")
        elif "/" in value:
            parsed = pd.to_datetime(value, format="%d/%m/%Y", errors="coerce")
        else:
            parsed = pd.to_datetime(value, errors="coerce")
    except (ValueError, OverflowError):
        return ""
    return "" if pd.isna(parsed) else parsed.strftime("%Y-%m-%d")


def get_article_meta(url: str, session: requests.Session) -> dict | None:
    response = session.get(url, timeout=15)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    def meta(name: str) -> str:
        tag = soup.find("meta", attrs={"name": name}) or soup.find("meta", attrs={"itemprop": name})
        return tag.get("content", "").strip() if tag else ""

    article_id = meta("tt_article_id")
    if not article_id:
        match = ARTICLE_URL.match(url)
        if not match:
            return None
        article_id = match.group(1)

    date = meta("pubdate") or meta("datePublished")
    if not date:
        date_tag = soup.select_one("span.date")
        found = re.search(r"\d{1,2}/\d{1,2}/\d{4}", date_tag.get_text()) if date_tag else None
        date = found.group(0) if found else ""

    title_tag = soup.select_one("h1.title-detail") or soup.find("h1")
    return {
        "article_id": article_id,
        "object_type": meta("tt_article_type") or "1",
        "site_id": meta("tt_site_id") or "1000000",
        "article_title": clean_html(title_tag.get_text()) if title_tag else "",
        "article_date": normalize_date(date),
        "article_url": url,
    }


def _to_row(item: dict, is_reply: bool) -> dict:
    return {
        "comment_id": str(item.get("comment_id", "")),
        "is_reply": is_reply,
        "comment": clean_html(item.get("content")),
        "likes": int(item.get("userlike") or 0),
    }


def fetch_comments(meta: dict, session: requests.Session, page_size: int = 50) -> list[dict]:
    rows, offset = [], 0
    while True:
        params = {
            "offset": offset, "limit": page_size, "frommobile": 0, "sort": "like",
            "is_onload": 0, "objectid": meta["article_id"],
            "objecttype": meta["object_type"], "siteid": meta["site_id"],
        }
        data = session.get(COMMENT_API, params=params, timeout=15).json().get("data") or {}
        items = data.get("items") or []
        for item in items:
            rows.append(_to_row(item, is_reply=False))
            replies = item.get("replys")
            if isinstance(replies, dict):
                rows.extend(_to_row(reply, is_reply=True) for reply in replies.get("items") or [])
        offset += page_size
        if not items or offset >= int(data.get("total") or 0):
            return rows
        pause(0.3, 0.7)


def crawl(articles: pd.DataFrame, max_per_article: int = 60, min_words: int = 3) -> pd.DataFrame:
    session = make_session()
    frames = []
    for row in tqdm(articles.itertuples(index=False), total=len(articles), desc="Bai bao"):
        try:
            meta = get_article_meta(row.url, session)
            if meta is None:
                tqdm.write(f"Bo qua (khong doc duoc ma bai): {row.url}")
                continue
            comments = pd.DataFrame(fetch_comments(meta, session))
        except (requests.RequestException, ValueError) as error:
            tqdm.write(f"Bo qua {row.url}: {error}")
            continue

        if comments.empty:
            continue
        comments = comments[comments["comment"].str.split().str.len() >= min_words]
        comments = comments.sort_values(["is_reply", "likes"], ascending=[True, False])
        comments = comments.head(max_per_article).copy()
        for key in ("article_id", "article_title", "article_date", "article_url"):
            comments[key] = meta[key]
        comments["policy_group"] = getattr(row, "policy_group", "")
        frames.append(comments)
        pause()

    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates("comment_id").drop_duplicates(["article_id", "comment"])
    return result[COLUMNS].reset_index(drop=True)


def search_articles(query: str, pages: int = 3) -> pd.DataFrame:
    session = make_session()
    rows = []
    for page in range(1, pages + 1):
        response = session.get(SEARCH_URL.format(query=quote(query), page=page), timeout=15)
        items = BeautifulSoup(response.text, "html.parser").select("article.item-news")
        if not items:
            break
        for item in items:
            link = item.select_one("h3.title-news a, h2.title-news a")
            href = link.get("href", "") if link else ""
            if ARTICLE_URL.match(href):
                rows.append({"url": href, "title": link.get_text(strip=True), "query": query})
        pause()
    found = pd.DataFrame(rows, columns=["url", "title", "query"])
    return found.drop_duplicates("url").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Thu thap binh luan VnExpress")
    commands = parser.add_subparsers(dest="command", required=True)

    comments_cmd = commands.add_parser("comments", help="Lay binh luan cua cac bai bao")
    source = comments_cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="CSV co cot url, policy_group")
    source.add_argument("--url", help="Link mot bai bao")
    comments_cmd.add_argument("--output", type=Path, required=True)
    comments_cmd.add_argument("--max-per-article", type=int, default=60)
    comments_cmd.add_argument("--min-words", type=int, default=3)

    search_cmd = commands.add_parser("search", help="Tim bai bao theo tu khoa")
    search_cmd.add_argument("query")
    search_cmd.add_argument("--pages", type=int, default=3)
    search_cmd.add_argument("--output", type=Path, help="CSV de luu ket qua (ghi noi tiep)")

    args = parser.parse_args()

    if args.command == "comments":
        articles = pd.read_csv(args.input) if args.input else pd.DataFrame({"url": [args.url]})
        result = crawl(articles, args.max_per_article, args.min_words)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"\nDa luu {len(result)} binh luan tu {result['article_id'].nunique()} bai vao {args.output}")
        if not result.empty:
            print(f"Binh luan goc: {(~result['is_reply']).sum()} | Tra loi: {result['is_reply'].sum()}")
            if result["policy_group"].astype(bool).any():
                print(result["policy_group"].value_counts().to_string())
    else:
        found = search_articles(args.query, args.pages)
        print(found.to_string(index=False) if not found.empty else "Khong tim thay bai nao.")
        if args.output and not found.empty:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            found.to_csv(args.output, mode="a", index=False, header=not args.output.exists(),
                         encoding="utf-8-sig")


if __name__ == "__main__":
    main()
