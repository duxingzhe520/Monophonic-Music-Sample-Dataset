#!/usr/bin/env python3
"""Export one dataset or generated JSONL row as a playable monophonic MIDI."""

import argparse
import json
from pathlib import Path

import mido

from build_melody_samples import STEPS_PER_QUARTER, decode_tokens, sample_tokens

TICKS_PER_QUARTER = 480


def select_sample(path, sample_id, index):
    position = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            if sample_id is not None or position == index:
                row = json.loads(line)
                if sample_id is None or row["sample_id"] == sample_id:
                    return row
            position += 1
    raise ValueError(f"sample not found: {sample_id if sample_id is not None else index}")


def export_sample(row, bpm, path):
    tokens, valid = sample_tokens(row)
    ticks_per_step = TICKS_PER_QUARTER // STEPS_PER_QUARTER
    numerator, denominator = map(int, row["meter"].split("/"))
    midi = mido.MidiFile(type=0, ticks_per_beat=TICKS_PER_QUARTER)
    track = midi.add_track("MELODY")
    track.append(mido.MetaMessage("time_signature", numerator=numerator, denominator=denominator))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    track.append(mido.Message("program_change", program=0))
    cursor = 0
    for start, end, pitch in decode_tokens(tokens):
        track.append(mido.Message("note_on", note=pitch, velocity=80,
                                  time=(start - cursor) * ticks_per_step))
        track.append(mido.Message("note_off", note=pitch, velocity=0,
                                  time=(end - start) * ticks_per_step))
        cursor = end
    track.append(mido.MetaMessage("end_of_track", time=(valid - cursor) * ticks_per_step))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        midi.save(file=handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--sample-id")
    selector.add_argument("--index", type=int, default=0, help="zero-based sample index")
    parser.add_argument("--bpm", type=float, default=100, help="quarter notes per minute")
    args = parser.parse_args()
    if args.index < 0 or not 5 <= args.bpm <= 1000:
        parser.error("expected an index >= 0 and BPM between 5 and 1000")
    try:
        export_sample(select_sample(args.input, args.sample_id, args.index), args.bpm, args.out)
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
