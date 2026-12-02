"""
target_app.py - A deliberately vulnerable practice web app for the Group 3 project.

It runs on this computer and is attacked only by 04_attack.py over localhost
(127.0.0.1), so it cannot be reached from Wi-Fi, the campus network or the internet.

Pages
    /             home page with links
    /login        POST username/password            -> target for brute force
    /search?q=    product search, unsafe SQL        -> target for SQL injection
    /greet?name=  echoes the name without escaping  -> target for reflected XSS

Run (in the project folder, with the venv active):
    python target_app.py                 # listens on 127.0.0.1:8080

Never expose this app on a real network. Stop it with Ctrl+C when you are not testing.
"""
import argparse
import sqlite3
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

DB = sqlite3.connect(":memory:", check_same_thread=False)
DB.executescript("""
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL);
INSERT INTO products (name, price) VALUES
  ('USB cable', 4.99), ('Laptop stand', 24.50), ('Wireless mouse', 15.00),
  ('Keyboard', 39.99), ('Monitor', 129.00), ('Webcam', 45.25);
CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT, password TEXT);
INSERT INTO users (username, password) VALUES ('admin', 'Gr0up3-not-in-any-list!');
""")

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Group 3 Lab Store</title></head>
<body style="font-family:Arial;max-width:640px;margin:40px auto">
<h2>Group 3 Lab Store (practice target)</h2>{body}
<p style="margin-top:30px"><a href="/">Home</a> | <a href="/login">Login</a> |
<a href="/search?q=mouse">Search</a> | <a href="/greet?name=Guest">Greeting</a></p></body></html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "LabStore/1.0"

    def _send(self, body, status=200):
        data = PAGE.format(body=body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):  # one short line per request
        sys.stdout.write(f"{self.client_address[0]} {self.command} {self.path[:80]} -> {args[1] if len(args) > 1 else ''}\n")

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path == "/":
            self._send("<p>Welcome. Use the links below.</p>")
        elif url.path == "/login":
            self._send('<form method="post" action="/login">User <input name="username"> '
                       'Password <input name="password" type="password"> <button>Log in</button></form>')
        elif url.path == "/search":
            term = q.get("q", [""])[0]
            sql = f"SELECT name, price FROM products WHERE name LIKE '%{term}%'"   # deliberately unsafe
            try:
                rows = DB.execute(sql).fetchall()
                items = "".join(f"<li>{n} - ${p}</li>" for n, p in rows) or "<li>No products found</li>"
                self._send(f"<p>Results for <b>{term}</b>:</p><ul>{items}</ul>")
            except sqlite3.Error as e:
                self._send(f"<p>Database error: {e}</p>", 500)
        elif url.path == "/greet":
            name = q.get("name", ["Guest"])[0]
            self._send(f"<p>Hello, {name}!</p>")                                # deliberately unescaped
        else:
            self._send("<p>Page not found.</p>", 404)

    def do_POST(self):
        if urlparse(self.path).path != "/login":
            return self._send("<p>Page not found.</p>", 404)
        length = int(self.headers.get("Content-Length", 0) or 0)
        form = parse_qs(self.rfile.read(length).decode(errors="replace"))
        user, pw = form.get("username", [""])[0], form.get("password", [""])[0]
        ok = DB.execute("SELECT 1 FROM users WHERE username=? AND password=?", (user, pw)).fetchone()
        self._send("<p>Login successful.</p>" if ok else "<p>Invalid username or password.</p>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1, your own Mac)")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    if a.host in ("0.0.0.0", "::", ""):
        sys.exit("Refusing to listen on all interfaces. Use 127.0.0.1 so only your own Mac can reach it.")
    try:
        srv = ThreadingHTTPServer((a.host, a.port), Handler)
    except OSError as e:
        sys.exit(f"Could not listen on {a.host}:{a.port} ({e}). Is another copy already running?")
    print(f"Practice target running at http://{a.host}:{a.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
