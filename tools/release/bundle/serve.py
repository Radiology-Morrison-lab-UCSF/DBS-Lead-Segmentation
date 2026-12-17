#!/usr/bin/env python3
"""LeadSeg local server (Python 3, standard library only). Same as serve.mjs: serves this folder on
http://127.0.0.1 only, with the cross-origin-isolation headers, then opens the browser.

    python3 serve.py [--port 5173] [--no-open] [--which-browser]

It opens Chrome if installed, else Edge, Brave or Chromium (the app needs WebGPU), else the default browser.
"""
import http.server
import os
import re
import shutil
import socketserver
import subprocess
import sys
import urllib.parse
import webbrowser
from functools import partial

ROOT = os.path.dirname(os.path.abspath(__file__))
# The models are shared with the command line and Slicer, one level up (<LeadSeg>/models/); the app is in this folder.
MODELS = next((d for d in (os.path.join(ROOT, "models"), os.path.join(os.path.dirname(ROOT), "models")) if os.path.isdir(d)),
              os.path.join(ROOT, "models"))
LOCAL_HOST = re.compile(r"^(localhost|127\.0\.0\.1)(:\d+)?$", re.IGNORECASE)
HEADERS = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
}


def open_browser(url, dry_run=False):
    """Open url in a WebGPU browser if one is installed; return its name, or None when the default was used."""
    if sys.platform == "darwin":
        for app in ("Google Chrome", "Microsoft Edge", "Brave Browser", "Chromium"):
            if subprocess.call(["open", "-Ra", app], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
                if not dry_run:
                    subprocess.Popen(["open", "-a", app, url])
                return app
    elif sys.platform.startswith("win"):
        env = os.environ
        for name, exe in (
            ("Google Chrome", os.path.join(env.get("ProgramFiles", ""), r"Google\Chrome\Application\chrome.exe")),
            ("Google Chrome", os.path.join(env.get("ProgramFiles(x86)", ""), r"Google\Chrome\Application\chrome.exe")),
            ("Google Chrome", os.path.join(env.get("LOCALAPPDATA", ""), r"Google\Chrome\Application\chrome.exe")),
            ("Microsoft Edge", os.path.join(env.get("ProgramFiles(x86)", ""), r"Microsoft\Edge\Application\msedge.exe")),
            ("Microsoft Edge", os.path.join(env.get("ProgramFiles", ""), r"Microsoft\Edge\Application\msedge.exe")),
        ):
            if os.path.isfile(exe):
                if not dry_run:
                    subprocess.Popen([exe, url])
                return name
    else:
        for name, binary in (("Google Chrome", "google-chrome"), ("Chromium", "chromium"), ("Chromium", "chromium-browser"), ("Microsoft Edge", "microsoft-edge")):
            if shutil.which(binary):
                if not dry_run:
                    subprocess.Popen([binary, url])
                return name
    if not dry_run:
        webbrowser.open(url)
    return None


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
        ".onnx": "application/octet-stream", ".mz3": "application/octet-stream", ".json": "application/json",
    }

    def end_headers(self):
        for k, v in HEADERS.items():
            self.send_header(k, v)
        # Only Vite's content-hashed /assets/ files may be cached; models, ORT and the page are always revalidated.
        path = urllib.parse.urlsplit(self.path).path
        self.send_header("Cache-Control", "max-age=3600" if path.startswith("/assets/") else "no-cache")
        super().end_headers()

    def translate_path(self, path):
        url_path = urllib.parse.urlsplit(path).path
        if url_path.startswith("/models/"):  # the shared models folder
            inside = super().translate_path("/" + url_path[len("/models/"):])  # sanitised, under ROOT
            return os.path.join(MODELS, os.path.relpath(inside, self.directory))
        return super().translate_path(path)

    def _local_host(self):
        """Answer only requests addressed to this computer by name (blocks DNS-rebinding pages)."""
        if LOCAL_HOST.fullmatch(self.headers.get("Host") or ""):
            return True
        self.send_error(403)
        return False

    def do_GET(self):
        if self._local_host():
            super().do_GET()

    def do_HEAD(self):
        if self._local_host():
            super().do_HEAD()

    def list_directory(self, path):  # never list folders
        self.send_error(404)

    def log_message(self, *args):  # quiet
        pass


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = False


def main():
    if "--which-browser" in sys.argv:
        print(open_browser("http://localhost/", dry_run=True) or "default browser")
        return
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 5173
    for p in range(port, port + 27):  # the requested port, else the next free one
        try:
            httpd = Server(("127.0.0.1", p), partial(Handler, directory=ROOT))
            break
        except OSError:
            continue
    else:
        sys.exit("No free port between %d and %d." % (port, port + 26))
    url = "http://localhost:%d/" % p
    print("LeadSeg is running at %s  (only this computer can reach it)" % url)
    print("Keep this window open while you use it; close it (or press Ctrl+C) to stop.")
    if "--no-open" not in sys.argv:
        used = open_browser(url)
        print("Opened in %s." % used if used else
              "Opened in your default browser. If that is not Chrome or Edge, copy the address into Chrome or Edge for full speed.")
    sys.stdout.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
