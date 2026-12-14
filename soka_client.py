"""Minimal SOKA Judge web client (stdlib). Credentials from env SOKA_USER / SOKA_PASS; cookies in .soka_cookies."""
import http.cookiejar, os, re, sys, urllib.parse, urllib.request, uuid

BASE = "https://soka.it-its.id"
CJ = http.cookiejar.LWPCookieJar(".soka_cookies")
if os.path.exists(".soka_cookies"):
    CJ.load(ignore_discard=True)
OP = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CJ))
OP.addheaders = [("User-Agent", "Mozilla/5.0 soka-client")]


def get(path):
    r = OP.open(BASE + path)
    CJ.save(ignore_discard=True)
    return r.geturl(), r.read().decode("utf-8", "replace")


def post(path, fields, files=None):
    if files:
        b = uuid.uuid4().hex
        parts = []
        for k, v in fields.items():
            parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        for k, (fn, data) in files.items():
            parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\n'
                         f'Content-Type: text/x-python\r\n\r\n'.encode() + data + b"\r\n")
        parts.append(f"--{b}--\r\n".encode())
        body = b"".join(parts)
        req = urllib.request.Request(BASE + path, data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    else:
        req = urllib.request.Request(BASE + path, data=urllib.parse.urlencode(fields).encode())
    r = OP.open(req)
    CJ.save(ignore_discard=True)
    return r.geturl(), r.read().decode("utf-8", "replace")


def csrf(html):
    m = re.search(r'name="csrf" value="([^"]+)"', html)
    return m.group(1) if m else ""


def login():
    url, html = get("/login")
    url, html = post("/login", {"csrf": csrf(html), "next": "/contests", "nrp": os.environ["SOKA_USER"],
                                "password": os.environ["SOKA_PASS"]})
    return url, html


def text(html):
    html = re.sub(r"(?s)<(script|style|head).*?</\1>", "", html)
    html = re.sub(r"<br\s*/?>|</(p|div|tr|li|h\d|section|label|option)>", "\n", html)
    t = re.sub(r"<[^>]+>", " ", html)
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n", t)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "login":
        u, h = login()
        print(u)
        print(text(h)[:1500])
    elif cmd == "get":
        u, h = get(sys.argv[2])
        print(u)
        print(h if len(sys.argv) > 3 and sys.argv[3] == "raw" else text(h))
