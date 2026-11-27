# Demonstration artifacts

These files come from the working local React/Express/MongoDB application.

- `consumer-research-packet.pdf`: a real two-page export downloaded through the
  React Export PDF control. Both rendered pages were visually inspected.
- `consumer-research-packet.html`: source-linked export of the same three pins.
- `consumer-research-packet.txt`: extracted PDF text for citation checking.
- `consumer-research-walkthrough.mp4`: a roughly 20-second sequence of genuine
  browser still captures, visibly labeled **not a live recording**. All frames
  derive from the current React UI; no mock interface is substituted.
- `walkthrough_manifest.json`: source image hashes, intended durations and video
  identity. `walkthrough_frames.txt` is the FFmpeg input list.

The demonstration compares selected Pioneer Urban and Ireo Grace source passages.
Notes identify questions for review rather than promising a legal outcome.

Recreate the walkthrough with:

```bash
.venv/bin/python scripts/create_demo_walkthrough.py
```

Use `docs/DEMO_SCRIPT.md` for the live research task. A still-image walkthrough
is a recovery aid; perform the actual search, review, notes and export operations
in the running website when presenting.
