import json
import os
import sys
import subprocess
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs


def _json_response(handler: BaseHTTPRequestHandler, status_code: int, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    handler.send_response(status_code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _sanitize_symbol(raw: str) -> str:
    raw = (raw or "").strip().upper()
    # keep only A-Z, 0-9, and dashes
    return "".join(ch for ch in raw if ("A" <= ch <= "Z") or ("0" <= ch <= "9") or ch == "-")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        sys.stderr.write("API: " + (format % args) + "\n")

    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                return _json_response(self, 200, {"status": "ok"})

            if parsed.path == "/companies":
                # Discover extracted 10-K/10-Q CSVs
                project_root = os.path.dirname(__file__)
                extracted_dir = os.path.join(project_root, "Data Files", "Raw Data", "Extracted Data")
                items = []
                pretty = {
                    "aapl": "Apple",
                    "googl": "Google",
                    "amzn": "Amazon",
                    "nvda": "Nvidia",
                    "tsla": "Tesla",
                }
                try:
                    for name in os.listdir(extracted_dir):
                        lower = name.lower()
                        if lower.startswith("extracted_data_10k_") and lower.endswith(".csv"):
                            symbol = lower.replace("extracted_data_10k_", "").replace(".csv", "")
                            display_sym = symbol.upper()
                            display = f"{pretty.get(symbol, display_sym)} ({display_sym}) - 10K"
                            rel_path = os.path.join("Data Files", "Raw Data", "Extracted Data", name).replace("\\", "/")
                            items.append({"symbol": symbol, "dtype": "10K", "display": display, "path": rel_path})
                        if lower.startswith("extracted_data_10q_") and lower.endswith(".csv"):
                            symbol = lower.replace("extracted_data_10q_", "").replace(".csv", "")
                            display_sym = symbol.upper()
                            display = f"{pretty.get(symbol, display_sym)} ({display_sym}) - 10Q"
                            rel_path = os.path.join("Data Files", "Raw Data", "Extracted Data", name).replace("\\", "/")
                            items.append({"symbol": symbol, "dtype": "10Q", "display": display, "path": rel_path})
                except FileNotFoundError:
                    items = []
                return _json_response(self, 200, {"status": "ok", "data": items})

            if parsed.path == "/extract":
                qs = parse_qs(parsed.query)
                symbol = _sanitize_symbol(qs.get("symbol", [""])[0])
                synonyms = {
                    "APPL": "AAPL",
                    "APPLE": "AAPL",
                    "GOOGLE": "GOOGL",
                    "ALPHABET": "GOOGL",
                    "TESLA": "TSLA",
                    "NVIDIA": "NVDA",
                    "MICROSOFT": "MSFT",
                    "AMAZON": "AMZN",
                    "META": "META",
                }
                symbol = synonyms.get(symbol, symbol)
                if not symbol:
                    return _json_response(self, 400, {"status": "error", "error": "Missing symbol"})

                # Run the extractor script by piping the symbol to stdin
                project_root = os.path.dirname(__file__)
                py_exe = os.path.join(project_root, "venv", "Scripts", "python.exe")
                script = os.path.join(project_root, "extract_company.py")
                if not os.path.exists(py_exe):
                    py_exe = sys.executable  # fallback to current Python
                if not os.path.exists(script):
                    return _json_response(self, 500, {"status": "error", "error": "extract_company.py not found"})

                try:
                    proc = subprocess.run(
                        [py_exe, script],
                        input=(symbol + "\n").encode("utf-8"),
                        cwd=project_root,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=60 * 10,  # up to 10 minutes
                    )
                except subprocess.TimeoutExpired:
                    return _json_response(self, 504, {"status": "error", "error": "Extraction timed out"})

                if proc.returncode != 0:
                    return _json_response(self, 500, {
                        "status": "error",
                        "error": proc.stderr.decode("utf-8", errors="ignore")[:2000]
                    })

                try:
                    train_script = os.path.join(project_root, "scripts", "pipeline.py")
                    if os.path.exists(train_script):
                        subprocess.Popen(
                            [py_exe, train_script, "--skip-extraction", "--skip-ratios", "--tickers", symbol.lower()],
                            cwd=project_root,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL
                        )
                except Exception:
                    pass

                return _json_response(self, 200, {
                    "status": "ok",
                    "data": {
                        "symbol": symbol,
                        "combined": f"Data Files/Processed Data/{symbol.lower()}_combined_df.csv"
                    }
                })

            # Not found
            return _json_response(self, 404, {"status": "error", "error": "Not Found"})
        except Exception as e:
            return _json_response(self, 500, {"status": "error", "error": str(e)})


def main():
    host = os.getenv("EDGAR_API_HOST", "localhost")
    port = int(os.getenv("EDGAR_API_PORT", "5001"))
    httpd = HTTPServer((host, port), Handler)
    print(f"API server listening on http://{host}:{port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
