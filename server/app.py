"""Minimal HTTP server for a batched array of standard units.

Prototype only: no authentication, no TLS.  Bind to localhost unless
you put it behind your own gateway.

Endpoints (JSON):
  GET  /health  -> {"status", "units", "backend", "device"}
  POST /reset   -> {"state_codes": [256 codes] or [[...], ...]} (optional)
  POST /step    -> {"inputs": [32 codes] or [[32 codes], ...],
                    "include_state": false}
                   returns {"outputs": [[32 codes], ...]}
  POST /run     -> {"inputs_sequence": [ <step inputs>, ... ],
                    "include_state": false}
                   returns {"outputs": [ [[32 codes], ...], ... ]}

Symbol codes are integers 0..63: code = (phase << 2) | amplitude.

Usage:
  python -m server.app --units 64 --port 8765
  python server/app.py --units 1024 --params params/example.dcp
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import Parameters  # noqa: E402

try:
    from .batch import UnitArray
except ImportError:  # run as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from batch import UnitArray  # type: ignore


def make_server(host: str, port: int, array: UnitArray) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep stdout clean
            pass

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length == 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self):
            if self.path == "/health":
                self._send(
                    200,
                    {
                        "status": "ok",
                        "units": array.num_units,
                        "backend": array.backend,
                        "device": array.device,
                        "active_connections_per_unit": array.active_connections_per_unit,
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                data = self._read_json()
                with lock:
                    if self.path == "/reset":
                        array.reset(data.get("state_codes"))
                        self._send(200, {"status": "reset", "units": array.num_units})
                    elif self.path == "/step":
                        outputs = array.step(data.get("inputs"))
                        payload = {"outputs": outputs.tolist()}
                        if data.get("include_state"):
                            payload["state_codes"] = array.state_codes.tolist()
                        if array.last_activity:
                            payload["activity"] = array.last_activity
                        self._send(200, payload)
                    elif self.path == "/run":
                        sequence = data.get("inputs_sequence")
                        if not isinstance(sequence, list):
                            raise ValueError("inputs_sequence must be a list")
                        outputs = array.run(sequence)
                        payload = {"outputs": outputs.tolist()}
                        if data.get("include_state"):
                            payload["state_codes"] = array.state_codes.tolist()
                        self._send(200, payload)
                    else:
                        self._send(404, {"error": "not found"})
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                self._send(400, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--units", type=int, default=64, help="number of standard units")
    parser.add_argument(
        "--params", default=str(root / "params" / "example.dcp"),
        help="order parameter file (.dcp), shared by all units",
    )
    parser.add_argument("--backend", default="auto", choices=["auto", "numpy", "torch"])
    parser.add_argument("--device", default=None, help="torch device, e.g. cuda or cpu")
    args = parser.parse_args()

    array = UnitArray(
        Parameters.load(args.params),
        num_units=args.units,
        backend=args.backend,
        device=args.device,
    )
    server = make_server(args.host, args.port, array)
    print(
        f"serving {array.num_units} units on http://{args.host}:{args.port} "
        f"(backend={array.backend}, device={array.device})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
