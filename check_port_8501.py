"""Return whether local TCP port 8501 is already occupied.

Exit codes for Start_Superstore_Analytics.bat:
  0 — occupied (do not start Streamlit)
  1 — free (safe to start)
  2 — check failed

Uses bind attempts only. connect_ex is not used: on Windows it can return
WSAEWOULDBLOCK (10035), which is inconclusive and must not mean "free".
"""

from __future__ import annotations

import socket
import sys

PORT = 8501


def port_is_busy() -> bool:
    busy = False
    for host in ("127.0.0.1", "0.0.0.0"):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind((host, PORT))
        except OSError:
            busy = True
        finally:
            sock.close()
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        try:
            sock.bind(("::", PORT))
        except OSError:
            busy = True
        finally:
            sock.close()
    except OSError:
        pass
    return busy


def main() -> int:
    try:
        return 0 if port_is_busy() else 1
    except Exception:
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
