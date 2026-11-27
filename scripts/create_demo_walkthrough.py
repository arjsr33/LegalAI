#!/usr/bin/env python3
"""Create a clearly labeled backup walkthrough from genuine browser captures."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/demo"
FRAMES = [("home", 3), ("search", 4), ("reader", 5), ("comparison", 4), ("packet", 5)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries, sources = [], []
    for name, duration in FRAMES:
        source = ROOT / f"output/screenshots/{name}.jpg"
        if not source.is_file():
            raise FileNotFoundError(source)
        entries.extend([f"file '{source.as_posix()}'", f"duration {duration}"])
        sources.append({"file": str(source.relative_to(ROOT)), "duration_seconds": duration,
                        "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    entries.append(f"file '{(ROOT / 'output/screenshots/packet.jpg').as_posix()}'")
    sequence = OUT / "walkthrough_frames.txt"
    sequence.write_text("\n".join(entries) + "\n")
    video = OUT / "consumer-research-walkthrough.mp4"
    filters = ("scale=1280:960:force_original_aspect_ratio=decrease,"
               "pad=1280:1000:(ow-iw)/2:(oh-ih-40)/2:color=0x102b3f,"
               "drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:"
               "text='Bharat Legal AI | Still-capture walkthrough - not a live recording':"
               "fontcolor=white:fontsize=18:x=(w-tw)/2:y=h-30")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
                    "-safe", "0", "-i", str(sequence), "-vf", filters, "-r", "24",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-t", str(sum(d for _, d in FRAMES)), str(video)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "null", "-"], check=True)
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                      "-of", "json", str(video)], capture_output=True, text=True, check=True).stdout)
    manifest = {"type": "still_capture_walkthrough", "is_live_interaction_recording": False,
                "description": "Unmodified genuine React UI captures shown sequentially with an explanatory footer.",
                "sources": sources, "video": str(video.relative_to(ROOT)), "bytes": video.stat().st_size,
                "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                "measured_duration_seconds": float(probe["format"]["duration"]), "decoded_without_errors": True}
    (OUT / "walkthrough_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"video": str(video), "bytes": video.stat().st_size}))


if __name__ == "__main__":
    main()
