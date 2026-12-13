"""Fetch selected Charades videos for the NA-VMR evaluation without downloading the full archive.

Reads only the needed members of the public 480p Charades archive through HTTP range requests and
checks each member's size and CRC. Media and labels stay in private local storage: the Charades
license forbids redistribution, so never commit the output directory.

Usage: python scripts/navmr_fetch_videos.py --ids ids.txt --output PRIVATE_DIR
"""

import argparse
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video_search.benchmark_data import ARCHIVE_URL, DataError, RangeReader, _safe_member, download_member


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", required=True, type=Path, help="Text file with one Charades video ID per line")
    parser.add_argument("--output", required=True, type=Path, help="Private directory; media goes to OUTPUT/media")
    args = parser.parse_args()
    wanted = sorted({line.strip() for line in args.ids.read_text(encoding="utf-8").splitlines() if line.strip()})
    proofs_path = args.output / "fetch-proofs.json"
    proofs = json.loads(proofs_path.read_text(encoding="utf-8")) if proofs_path.exists() else {}
    with RangeReader(ARCHIVE_URL) as remote, zipfile.ZipFile(remote) as archive:
        entries = {PurePosixPath(info.filename).stem: info for info in archive.infolist() if info.filename.endswith(".mp4")}
        missing = [video for video in wanted if video not in entries]
        if missing:
            raise DataError("Selected videos are missing from the archive", video_ids=missing[:20], count=len(missing))
        for info in (entries[video] for video in wanted):
            _safe_member(info)
        for number, video in enumerate(wanted, 1):
            info = entries[video]
            proof = download_member(archive, info, args.output / "media" / f"{video}.mp4")
            proofs[video] = {**proof, "member": info.filename, "archive_etag": remote.etag}
            if number % 25 == 0 or number == len(wanted):
                proofs_path.write_text(json.dumps(proofs, indent=1, sort_keys=True), encoding="utf-8")
                print(json.dumps({"event": "fetch_progress", "done": number, "total": len(wanted)}), flush=True)


if __name__ == "__main__":
    main()
