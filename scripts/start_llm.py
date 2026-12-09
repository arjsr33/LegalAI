#!/usr/bin/env python3
"""Start the pinned Qwen CPU server; all weights/runtime files stay in the project."""

from setup_llm import run_server


if __name__ == "__main__":
    raise SystemExit(run_server())
