"""Mở bản Windows bằng trình duyệt mặc định, chạy tất cả mô hình ngay trên máy."""
import argparse
import ctypes
import http.client
import multiprocessing
import os
import sys
import time
import traceback
from pathlib import Path

TITLE = "VnExpress NLP"
SIGNATURE = b"VnExpress NLP - 2026.12 article"
HOST = "127.0.0.1"


def close_splash():
    try:
        import pyi_splash
        if pyi_splash.is_alive():
            pyi_splash.close()
    except (ImportError, RuntimeError, OSError):
        pass


def notify(message):
    if "--no-browser" in sys.argv:
        target = Path(os.environ["TEMP"]) / "VnExpress-NLP-startup.log"
        target.write_text(message, encoding="utf-8")
    else:
        ctypes.windll.user32.MessageBoxW(0, message, TITLE, 0x10)


def is_online(port):
    connection = http.client.HTTPConnection(HOST, port, timeout=0.45)
    try:
        connection.request("GET", "/desktop/id")
        response = connection.getresponse()
        return response.status == 200 and response.read(64) == SIGNATURE
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def open_browser(port, silent):
    close_splash()
    if not silent:
        url = f"http://{HOST}:{port}/"
        try:
            os.startfile(url)
        except OSError:
            notify(f"Ứng dụng đã sẵn sàng. Hãy mở {url} trong trình duyệt.")


def start():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8512)
    args = parser.parse_args()
    ports = range(args.port, args.port+6)
    for port in ports:
        if is_online(port):
            open_browser(port, args.no_browser)
            return

    sys.dont_write_bytecode = True
    import app
    import tornado.ioloop
    import tornado.web
    from concurrent.futures import ThreadPoolExecutor

    loop = tornado.ioloop.IOLoop.current()
    last_seen = time.monotonic()

    class AppID(app.Handler):
        def get(self):
            self.finish(SIGNATURE)

    class Heartbeat(app.Handler):
        def post(self):
            nonlocal last_seen
            last_seen = time.monotonic()
            self.finish({"ok": True})

    class Exit(app.Handler):
        def post(self):
            self.finish({"closed": True})
            loop.call_later(0.5, loop.stop)

    class Window(app.Home):
        def get(self):
            nonlocal last_seen
            last_seen = time.monotonic()
            self.set_header("Content-Type", "text/html; charset=utf-8")
            html = (app.APP_DIR / "index.html").read_text(encoding="utf-8")
            self.finish(html.replace("<body>", '<body data-desktop="true">', 1))

    routes = [
        (r"/", Window), (r"/test.csv", app.Sample),
        (r"/api/evaluate", app.Evaluate), (r"/api/status/([a-f0-9]{32})", app.Status),
        (r"/export/([a-f0-9]{32})", app.Export),
        (r"/desktop/id", AppID), (r"/desktop/alive", Heartbeat),
        (r"/desktop/exit", Exit),
    ]
    with ThreadPoolExecutor(max_workers=1) as worker:
        jobs = {}
        server = tornado.web.Application(routes, jobs=jobs, worker=worker, lab=app.Lab())
        for port in ports:
            try:
                httpd = server.listen(port, address=HOST, max_body_size=app.MAX_BYTES+65536)
                break
            except OSError:
                if is_online(port):
                    open_browser(port, args.no_browser)
                    return
        else:
            raise RuntimeError("Chưa mở được cổng trên máy. Vui lòng thử lại.")

        def check_window():
            running = any(j["state"] == "running" for j in jobs.values())
            if not running and time.monotonic()-last_seen > 600:
                loop.stop()

        check = tornado.ioloop.PeriodicCallback(check_window, 30000)
        check.start()
        open_browser(port, args.no_browser)
        loop.start()
        httpd.stop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    try:
        start()
    except Exception as exc:
        close_splash()
        details = traceback.format_exc() if "--no-browser" in sys.argv else str(exc)
        notify("Ứng dụng không khởi động được.\n\n" + details)
