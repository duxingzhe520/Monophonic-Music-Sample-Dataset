#!/usr/bin/env python3
"""Build strict, single-voice melody windows from ACFS MusicXML using stdlib."""

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from pathlib import Path

HOLD = 128
REST = 129
PAD = 130
STEPS = 128
STEPS_PER_QUARTER = 4
PITCH_CLASSES = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
METERS = {"2/4": 2, "3/4": 3, "4/4": 4, "3/8": Fraction(3, 2)}
# Stable IDs for an independent categorical model condition.
STYLE_TO_ID = {"chinese_folk": 0, "pop": 1}


def read_score(path):
    """Return note events, bar boundaries and bar-level issues."""
    root = ET.parse(path).getroot()
    parts = root.findall("part")
    if root.tag != "score-partwise" or len(parts) != 1:
        raise ValueError("unsupported_score_layout")
    events, bars, flagged = [], [], {}
    cursor = Fraction(0)
    divisions, meter, voice = None, None, None
    active = None
    active_bar = None
    for index, bar in enumerate(parts[0].findall("measure")):
        start = cursor
        for item in bar:
            if item.tag == "attributes":
                value = item.findtext("divisions")
                if value is not None:
                    divisions = int(value)
                time = item.find("time")
                if time is not None:
                    meter = f"{time.findtext('beats')}/{time.findtext('beat-type')}"
                transposition = item.find("transpose")
                if transposition is not None:
                    raise ValueError("transposing_part")
                continue
            if item.tag in {"backup", "forward"}:
                raise ValueError("unsupported_voice_timing")
            if item.tag == "barline" and any(item.find(k) is not None for k in ("repeat", "ending")):
                raise ValueError("repeat_requires_review")
            if item.tag != "note":
                continue
            if any(item.find(k) is not None for k in ("chord", "grace", "unpitched")):
                raise ValueError("unsupported_note")
            current_voice = (item.findtext("voice", "1"), item.findtext("staff", "1"))
            if voice is not None and voice != current_voice:
                raise ValueError("multiple_voices")
            voice = current_voice
            if not divisions or divisions < 0:
                raise ValueError("invalid_divisions")
            duration = Fraction(int(item.findtext("duration", "0")), divisions)
            if duration <= 0:
                if duration < 0:
                    raise ValueError("negative_duration")
                flagged[index] = "zero_duration"
                continue
            end = cursor + duration
            if item.find("rest") is not None:
                if active is not None:
                    flagged.setdefault(active_bar, "broken_tie")
                    flagged.setdefault(index, "broken_tie")
                    active = None
            else:
                pitch = item.find("pitch")
                if pitch is None:
                    raise ValueError("missing_pitch")
                midi = 12 * (int(pitch.findtext("octave")) + 1)
                midi += PITCH_CLASSES[pitch.findtext("step")] + int(pitch.findtext("alter", "0"))
                if not 0 <= midi <= 127:
                    raise ValueError("pitch_out_of_range")
                ties = {t.get("type") for t in item.findall("tie")}
                if not ties:
                    ties = {t.get("type") for t in item.findall("notations/tied")}
                if "stop" in ties and active == midi:
                    events[-1] = (events[-1][0], end, midi)
                else:
                    if "stop" in ties or active is not None:
                        flagged.setdefault(index, "broken_tie")
                    if active is not None:
                        flagged.setdefault(active_bar, "broken_tie")
                    events.append((cursor, end, midi))
                active = midi if "start" in ties else None
                active_bar = index
            cursor = end
        bars.append((bar.get("number"), start, cursor, meter))
    if active is not None:
        flagged.setdefault(active_bar, "broken_tie")
    if not events:
        raise ValueError("no_pitched_notes")
    return events, bars, flagged


def encode_window(events, start, end, valid_steps):
    """Reject partial boundary notes and any off-grid onset or offset."""
    tokens = [REST] * valid_steps + [PAD] * (STEPS - valid_steps)
    selected = []
    for onset, offset, pitch in events:
        if offset <= start or onset >= end:
            continue
        if onset < start or offset > end:
            return None, "cross_boundary_note"
        first = (onset - start) * STEPS_PER_QUARTER
        last = (offset - start) * STEPS_PER_QUARTER
        if first.denominator != 1 or last.denominator != 1:
            return None, "off_grid"
        first, last = int(first), int(last)
        tokens[first] = pitch
        tokens[first + 1:last] = [HOLD] * (last - first - 1)
        selected.append((first, last, pitch))
    if not selected:
        return None, "all_rest"
    if decode_tokens(tokens) != selected:
        raise RuntimeError("token round trip failed")
    return tokens, None


def decode_tokens(tokens):
    """Return integer grid (onset, offset, pitch) events."""
    events = []
    padding = False
    for time, token in enumerate(tokens):
        if token == PAD:
            padding = True
            continue
        if padding:
            raise ValueError("PAD must form a trailing suffix")
        if token == HOLD:
            if not events or events[-1][1] != time:
                raise ValueError("orphan HOLD")
            start, _, pitch = events[-1]
            events[-1] = (start, time + 1, pitch)
        elif 0 <= token < HOLD:
            events.append((time, time + 1, token))
        elif token != REST:
            raise ValueError(f"invalid token: {token}")
    return events


def to_piano_roll(tokens):
    """Return [onset/sustain][time][pitch]; mask padding using valid_steps."""
    roll = [[[0] * 128 for _ in tokens] for _ in range(2)]
    for start, end, pitch in decode_tokens(tokens):
        roll[0][start][pitch] = 1
        for time in range(start + 1, end):
            roll[1][time][pitch] = 1
    return roll


def segment_layout(meter):
    steps_per_bar = int(STEPS_PER_QUARTER * METERS[meter])
    bars = STEPS // steps_per_bar
    return bars, bars * steps_per_bar


def sample_tokens(row):
    """Validate a JSONL row and return its sequence and musical length."""
    meter = row.get("meter")
    tokens = row.get("tokens")
    if meter not in METERS or row.get("steps_per_quarter") != STEPS_PER_QUARTER:
        raise ValueError("unsupported meter or time resolution")
    _, expected = segment_layout(meter)
    valid = row.get("valid_steps", expected)
    if not isinstance(tokens, list) or len(tokens) != STEPS or type(valid) is not int:
        raise ValueError("expected 128 integer tokens and integer valid_steps")
    if (valid != expected or any(type(token) is not int for token in tokens)
            or any(not 0 <= token <= REST for token in tokens[:valid])
            or tokens[valid:] != [PAD] * (STEPS - valid)):
        raise ValueError("tokens or padding do not match the meter")
    decode_tokens(tokens)
    return tokens, valid


def windows(events, bars, meter, flagged):
    quarters_per_bar = METERS[meter]
    span, valid_steps = segment_layout(meter)
    starts = [onset for onset, _, _ in events]
    ends = [offset for _, offset, _ in events]
    if len(bars) < span:
        yield None, "too_few_measures"
    for index in range(len(bars) - span + 1):
        window = bars[index:index + span]
        if any(i in flagged for i in range(index, index + span)):
            yield None, "flagged_measure"
            continue
        if any(end - start != quarters_per_bar for _, start, end, _ in window):
            yield None, "measure_length_mismatch"
            continue
        first, start, _, _ = window[0]
        last, _, end, _ = window[-1]
        lo = bisect_right(ends, start)
        hi = bisect_right(starts, end, lo)
        tokens, reason = encode_window(events[lo:hi], start, end, valid_steps)
        if reason:
            yield None, reason
        else:
            yield {
                "start_bar_index": index,
                "bar_numbers": [first, last],
                "start_quarters": str(start),
                "valid_steps": valid_steps,
                "tokens": tokens,
            }, None


def fingerprint(events):
    start, _, base = events[0]
    return tuple((on - start, off - on, pitch - base) for on, off, pitch in events)


def split_groups(songs):
    """Merge linked songs, exact transposed melodies and matching titles within a volume."""
    parents = {record["id"]: record["id"] for record, _ in songs}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    keys = {}
    for record, events in songs:
        sid = record["id"]
        title = re.sub(r"\s+", "", record["title"] or "")
        groups = [("source", record["suggested_split_group"]), ("melody", fingerprint(events))]
        if title:
            groups.append(("title", record["volume_id"], title))
        for group in groups:
            if group[-1]:
                left, right = sorted((find(sid), find(keys.setdefault(group, sid))))
                parents[right] = left
    return {key: find(key) for key in parents}


def split_for_group(group):
    bucket = int.from_bytes(hashlib.sha256(group.encode()).digest()[:4], "big")
    fraction = bucket / 2**32
    return "train" if fraction < 0.8 else "validation" if fraction < 0.9 else "test"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="new output directory")
    ap.add_argument("--volumes", nargs="+")
    ap.add_argument("--metadata-root", type=Path,
                    help="ACFS metadata directory containing curated/ and assets.jsonl")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    metadata = args.metadata_root or (repo / "metadata")
    if not (metadata / "assets.jsonl").is_file() or not (metadata / "curated").is_dir():
        ap.error("provide the ACFS metadata directory with --metadata-root")
    sources = sorted((metadata / "curated").glob("*.jsonl"))
    if args.volumes:
        unknown = set(args.volumes) - {f.stem for f in sources}
        if unknown:
            ap.error(f"unknown volumes: {', '.join(sorted(unknown))}")
        sources = [f for f in sources if f.stem in args.volumes]
    with (metadata / "assets.jsonl").open(encoding="utf-8") as handle:
        hashes = {r["path"]: r["sha256"] for r in map(json.loads, handle)}
    coverage, audit, songs, segments = Counter(), [], [], {}
    for source in sources:
        with source.open(encoding="utf-8") as handle:
            records = list(map(json.loads, handle))
        for r in records:
            coverage["metadata_records"] += 1
            relpath = r["assets"]["musicxml"]
            if not relpath or not (args.data_root / relpath).is_file():
                coverage["missing_musicxml"] += 1
                continue
            path = args.data_root / relpath
            sid = r["id"]
            row = {"song_id": sid, "path": relpath}
            audit.append(row)
            coverage["present_musicxml"] += 1
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes.get(relpath):
                row["status"] = "hash_mismatch"
                continue
            if r["empty_score"] or r["catalogue"]["source_role"] != "song_or_song_part":
                row["status"] = "excluded_source_role"
                continue
            try:
                events, bars, flagged = read_score(path)
            except (ValueError, KeyError, TypeError, ET.ParseError) as exc:
                row.update(status="parse_rejected", reason=str(exc))
                continue
            meter = r["fields"]["meter"]["value"]
            row.update(header_meter=meter, xml_meters=sorted({m or "unknown" for *_, m in bars}),
                       bar_lengths=dict(Counter(str(end - start) for _, start, end, _ in bars)),
                       flagged_measures=flagged)
            songs.append((r, events))
            if meter not in METERS:
                row["status"] = "unsupported_header_meter"
                continue
            rejections, accepted = Counter(), []
            for sample, reason in windows(events, bars, meter, flagged):
                if reason:
                    rejections[reason] += 1
                else:
                    accepted.append(sample)
            row.update(status="accepted" if accepted else "no_clean_window",
                       segments=len(accepted), rejected_windows=dict(rejections))
            segments[sid] = accepted
    if not coverage["present_musicxml"]:
        ap.error("no MusicXML found under --data-root for the selected volumes")

    groups = split_groups(songs)
    counts, meter_counts = Counter(), Counter()
    group_counts = {}
    args.out.mkdir(parents=True)
    with (args.out / "samples.jsonl").open("w", encoding="utf-8") as handle:
        for r, _ in songs:
            sid, group = r["id"], groups[r["id"]]
            split = split_for_group(group)
            for sample in segments.get(sid, []):
                sample.update(sample_id=f"{sid}@{sample['start_bar_index']}",
                              source_dataset="ACFS", style="chinese_folk", song_id=sid,
                              group_id=group, split=split, source_path=r["assets"]["musicxml"],
                              meter=r["fields"]["meter"]["value"], steps_per_quarter=STEPS_PER_QUARTER)
                handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
                counts[split] += 1
                meter_counts[sample["meter"]] += 1
                group_counts.setdefault(split, set()).add(group)
    rejected = Counter()
    for row in audit:
        rejected.update(row.get("rejected_windows", {}))
    report = {"encoding": {"pitch_tokens": [0, 127], "hold": HOLD, "rest": REST, "pad": PAD,
                           "steps": STEPS, "steps_per_quarter": STEPS_PER_QUARTER},
              "style_to_id": STYLE_TO_ID,
              "coverage": dict(coverage), "songs_by_status": dict(Counter(row["status"] for row in audit)),
              "window_rejections": dict(rejected),
              "samples_by_meter": dict(meter_counts),
              "samples_by_split": dict(counts),
              "groups_by_split": {k: len(v) for k, v in group_counts.items()}, "songs": audit}
    (args.out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "songs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
