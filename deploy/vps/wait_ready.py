#!/usr/bin/env python3
"""Bounded loopback readiness checks for the independent user services."""
import argparse
import json
import socket
import time
import urllib.request
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--http")
    choice.add_argument("--tcp", type=int)
    parser.add_argument("--timeout", type=float, default=90)
    arguments = parser.parse_args()
    if not 1 <= arguments.timeout <= 600:
        parser.error("Use a timeout between 1 and 600 seconds")
    if arguments.tcp is not None and not 1024 <= arguments.tcp <= 65535:
        parser.error("Use an unprivileged TCP port")
    if arguments.http:
        target = urlsplit(arguments.http)
        if target.scheme != "http" or target.hostname != "127.0.0.1" or target.username or target.password:
            parser.error("Readiness HTTP targets must use http://127.0.0.1")
    deadline = time.monotonic() + arguments.timeout
    while time.monotonic() < deadline:
        try:
            if arguments.tcp is not None:
                with socket.create_connection(("127.0.0.1", arguments.tcp), timeout=1):
                    return
            else:
                with urllib.request.urlopen(arguments.http, timeout=2) as response:
                    payload = json.load(response)
                if payload.get("status") in ("ready", "ok"):
                    return
        except (OSError, ValueError):
            pass
        time.sleep(0.5)
    raise SystemExit("Loopback dependency did not become ready within the startup timeout")


if __name__ == "__main__":
    main()
