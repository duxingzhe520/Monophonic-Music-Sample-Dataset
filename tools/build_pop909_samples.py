#!/usr/bin/env python3
"""Convert canonical POP909 MELODY tracks to the ACFS sample JSONL format."""

import argparse
import json
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path

from build_melody_samples import (
    HOLD, METERS, PAD, REST, STEPS, STEPS_PER_QUARTER, STYLE_TO_ID,
    split_for_group, windows,
)


def read_melody(midi):
    tracks = [track for track in midi.tracks if track.name.strip().upper() == "MELODY"]
    if len(tracks) != 1:
        raise ValueError("expected exactly one MELODY track")
    active = defaultdict(deque)
    notes = []
    tick = 0
    for msg in tracks[0]:
        tick += msg.time
        if msg.type not in ("note_on", "note_off"):
            continue
        key = msg.channel, msg.note
        if msg.type == "note_on" and msg.velocity > 0:
            active[key].append(tick)
        else:
            if key not in active:
                raise ValueError("unmatched MELODY note-off")
            start = active[key].popleft()
            if not active[key]:
                del active[key]
            if tick > start:
                notes.append((start, tick, msg.note))
    if active or not notes:
        raise ValueError("MELODY track is empty or has unterminated notes")
    return sorted(notes)


def read_midi_timing(midi, mido):
    """Keep absolute timing, including tempo and meter changes."""
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("unsupported MIDI timing")
    tick = 0
    times = {0: (0, 500000)}
    meters = {}
    for msg in mido.merge_tracks(midi.tracks):
        tick += msg.time
        if msg.type == "set_tempo":
            last_tick = next(reversed(times))
            seconds, tempo = times[last_tick]
            seconds += mido.tick2second(tick - last_tick, midi.ticks_per_beat, tempo)
            times[tick] = (seconds, msg.tempo)
        elif msg.type == "time_signature":
            meters[tick] = f"{msg.numerator}/{msg.denominator}"
    return tick, times, meters or {0: None}


def read_downbeats(path, times, ticks_per_beat, mido):
    """Convert both POP909 beat_midi.txt downbeat hypotheses to MIDI ticks."""
    anchors = ([], [])
    tempo_ticks = list(times)
    tempo_seconds = [seconds for seconds, _ in times.values()]
    previous = -1
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        seconds, simple, compound = map(float, line.split())
        if not seconds >= 0 or seconds == float("inf") or seconds <= previous:
            raise ValueError("invalid beat_midi timestamps")
        if simple not in (0, 1) or compound not in (0, 1):
            raise ValueError("invalid beat_midi downbeat flags")
        previous = seconds
        base = tempo_ticks[bisect_right(tempo_seconds, seconds) - 1]
        base_seconds, tempo = times[base]
        tick = base + mido.second2tick(seconds - base_seconds, ticks_per_beat, tempo)
        for column, flag in zip(anchors, (simple, compound)):
            if flag and (not column or tick > column[-1]):
                column.append(tick)
    return anchors


def downbeat_runs(anchors, section_start, section_end, bar_ticks):
    """Find stretches of complete bars consistent with the MIDI time signature."""
    start, length = None, 0
    for left, right in zip(anchors, anchors[1:]):
        if left < section_start or right > section_end:
            continue
        if abs((right - left) - bar_ticks) <= 1:
            if length and abs(right - (start + (length + 1) * bar_ticks)) > 1:
                yield start, length
                length = 0
            if not length:
                start = left
            length += 1
        elif length:
            yield start, length
            start, length = None, 0
    if length:
        yield start, length


def audio_meter_hint(path):
    """Use a consistent beat count between annotated audio downbeats."""
    if not path.is_file():
        return None
    beats = [float(line.split()[1]) for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    downbeats = [i for i, beat in enumerate(beats) if beat == 1]
    bars = list(zip(downbeats, downbeats[1:]))
    counts = Counter(right - left for left, right in bars
                     if beats[left:right] == list(range(1, right - left + 1)))
    if counts:
        beats_per_bar, count = counts.most_common(1)[0]
        meter = f"{beats_per_bar}/4"
        if meter in METERS and count >= 3 and 5 * count >= 4 * len(bars):
            return meter
    return None


def monophonic_grid(notes, origin, ticks_per_beat, bar_ticks, number_of_bars):
    """Quantize performance timings; mark bars containing overlapping notes."""
    end_tick = origin + number_of_bars * bar_ticks
    steps_per_bar = bar_ticks * STEPS_PER_QUARTER // ticks_per_beat

    def grid(tick):
        return (Fraction((tick - origin) * STEPS_PER_QUARTER, ticks_per_beat)
                + Fraction(1, 2)) // 1

    quantized = []
    for start, end, pitch in notes:
        if end <= origin or start >= end_tick:
            continue
        left = grid(start)
        quantized.append((left, max(left + 1, grid(end)), pitch))

    events, flagged = [], {}

    def collect(cluster, end):
        if len(cluster) == 1:
            left, right, pitch = cluster[0]
            events.append((Fraction(left, STEPS_PER_QUARTER),
                           Fraction(right, STEPS_PER_QUARTER), pitch))
        elif cluster:
            first_bar = max(0, cluster[0][0] // steps_per_bar)
            last_bar = min(number_of_bars - 1, (end - 1) // steps_per_bar)
            for index in range(first_bar, last_bar + 1):
                flagged[index] = "overlapping_melody_after_quantization"

    cluster, last_end = [], 0
    for note in sorted(set(quantized)):
        if cluster and note[0] >= last_end:
            collect(cluster, last_end)
            cluster = []
        last_end = max(last_end, note[1]) if cluster else note[1]
        cluster.append(note)
    collect(cluster, last_end)
    return events, flagged


def song_samples(path, mido):
    midi = mido.MidiFile(path)
    end_tick, tempos, meters = read_midi_timing(midi, mido)
    notes = read_melody(midi)
    ticks_per_beat = midi.ticks_per_beat
    downbeats = read_downbeats(path.with_name("beat_midi.txt"), tempos, ticks_per_beat, mido)
    rejections = Counter()
    offset = 0
    samples, alignment = [], []
    meter_items = list(meters.items())
    for (start_tick, midi_meter), section_end in zip(meter_items, [*list(meters)[1:], end_tick]):
        meter = midi_meter
        meter_source = "midi"
        if midi_meter in (None, "1/4") and len(meter_items) == 1:
            meter = audio_meter_hint(path.with_name("beat_audio.txt"))
            meter_source = "audio_beat_order"
        if meter not in METERS:
            rejections["unsupported_midi_meter"] += 1
            continue
        quarters_per_bar = METERS[meter]
        bar_ticks = quarters_per_bar * ticks_per_beat
        runs_by_column = [
            list(downbeat_runs(column, start_tick, section_end, bar_ticks))
            for column in downbeats
        ]
        column = max(range(len(runs_by_column)),
                     key=lambda i: sum(length for _, length in runs_by_column[i]))
        if not runs_by_column[column]:
            rejections["no_meter_aligned_downbeats"] += 1
        for origin, number_of_bars in runs_by_column[column]:
            events, flagged = monophonic_grid(notes, origin, ticks_per_beat, bar_ticks,
                                             number_of_bars)
            absolute_start = Fraction(origin, ticks_per_beat)
            bars = [
                (str(offset + i + 1), i * quarters_per_bar, (i + 1) * quarters_per_bar, meter)
                for i in range(number_of_bars)
            ]
            alignment.append({"meter": meter, "meter_source": meter_source,
                              "first_downbeat_tick": origin,
                              "downbeat_column": column + 2, "bars": number_of_bars,
                              "bars_with_overlap": len(flagged)})
            for sample, reason in windows(events, bars, meter, flagged):
                if reason:
                    rejections[reason] += 1
                    continue
                sample["start_bar_index"] += offset
                sample["start_quarters"] = str(absolute_start + Fraction(sample["start_quarters"]))
                sample["meter"] = meter
                samples.append(sample)
            offset += number_of_bars
    return samples, rejections, alignment, list(meters.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path,
                        help="POP909-Dataset checkout or its POP909 directory")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--songs", nargs="+", help="optional song IDs, e.g. 001 002")
    args = parser.parse_args()
    try:
        import mido
    except ImportError:
        parser.exit(1, "Install the MIDI reader with: python3 -m pip install mido\n")

    root = args.data_root
    song_root = root / "POP909" if (root / "POP909").is_dir() else root
    paths = {
        folder.name: folder / f"{folder.name}.mid"
        for folder in sorted(song_root.glob("[0-9][0-9][0-9]")) if folder.is_dir()
    }
    if args.songs:
        missing = sorted(set(args.songs) - paths.keys())
        if missing:
            parser.error(f"song directories not found: {', '.join(missing)}")
        paths = {key: paths[key] for key in sorted(set(args.songs))}
    if not any(path.is_file() for path in paths.values()):
        parser.error("no canonical POP909 MIDI files found; check --data-root and clone status")

    counts, meter_counts, rejections, statuses = Counter(), Counter(), Counter(), Counter()
    groups = defaultdict(set)
    audit_rows = []
    args.out.mkdir(parents=True)
    with (args.out / "samples.jsonl").open("w", encoding="utf-8") as output:
        for number, path in paths.items():
            sid = f"pop909:{number}"
            source_path = path.relative_to(root).as_posix()
            row = {"song_id": sid, "path": source_path}
            audit_rows.append(row)
            try:
                samples, rejected, alignment, midi_meters = song_samples(path, mido)
            except (OSError, EOFError, IndexError, ValueError) as exc:
                row.update(status="parse_rejected", reason=str(exc))
                statuses[row["status"]] += 1
                continue
            status = "accepted" if samples else "no_clean_window"
            row.update(status=status, segments=len(samples), rejected_windows=dict(rejected),
                       midi_meters=midi_meters, alignment=alignment)
            statuses[status] += 1
            rejections.update(rejected)
            split = split_for_group(sid)
            for sample in samples:
                sample.update(sample_id=f"{sid}@{sample['start_bar_index']}",
                              source_dataset="POP909", style="pop", song_id=sid,
                              group_id=sid, split=split, source_path=source_path,
                              steps_per_quarter=STEPS_PER_QUARTER)
                output.write(json.dumps(sample, ensure_ascii=False) + "\n")
                counts[split] += 1
                meter_counts[sample["meter"]] += 1
                groups[split].add(sid)

    report = {
        "encoding": {"pitch_tokens": [0, 127], "hold": HOLD, "rest": REST, "pad": PAD,
                     "steps": STEPS, "steps_per_quarter": STEPS_PER_QUARTER},
        "style_to_id": STYLE_TO_ID,
        "songs_by_status": dict(statuses),
        "window_rejections": dict(rejections),
        "samples_by_meter": dict(meter_counts),
        "samples_by_split": dict(counts),
        "groups_by_split": {key: len(value) for key, value in groups.items()},
        "songs": audit_rows,
    }
    (args.out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "songs"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
