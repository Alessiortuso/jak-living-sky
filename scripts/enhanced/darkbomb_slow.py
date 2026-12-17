"""Jak Living Sky: the Dark Blast's sound slowed as Jak 2's is in its slow motion (its sounds go with the game's
clock, lower and slower): the same curve as collectables.gc's dark-blast-fx, the sound read at the clock's speed.

    python scripts/enhanced/darkbomb_slow.py <in.wav> <out.wav>
"""
import sys
import wave

import numpy as np


def rates(sr):
    # (dark-blast-fx, frame by frame at 60 fps: its clock's speed each real frame)
    pos, vel, out = 1.0, -8.0, []
    while True:
        dt = pos / 60.0
        pos += vel * dt
        vel += 4.0 * dt
        if pos > 1.0:
            break
        if pos < 0.05:
            pos, vel = 0.05, 1.0
        out.append(min(1.0, pos))
    return out


def main():
    src, dst = sys.argv[1:3]
    w = wave.open(src)
    sr, ch = w.getframerate(), w.getnchannels()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, ch).astype(np.float32)
    r = rates(sr)
    # (each output sample: where in the sound it is, the clock's speed added up; after the curve at full speed)
    n_curve = int(len(r) * sr / 60)
    rr = np.repeat(np.array(r, dtype=np.float64), int(np.ceil(sr / 60)))[:n_curve]
    p = np.concatenate([[0.0], np.cumsum(rr)])
    rest = len(x) - p[-1]
    if rest > 0:
        p = np.concatenate([p, p[-1] + np.arange(1, int(rest) + 1)])
    p = p[p < len(x) - 1]
    i = p.astype(np.int64)
    f = (p - i)[:, None]
    y = x[i] * (1 - f) + x[i + 1] * f
    o = wave.open(dst, "wb")
    o.setnchannels(ch)
    o.setsampwidth(2)
    o.setframerate(sr)
    o.writeframes(np.clip(y, -32768, 32767).astype(np.int16).tobytes())
    print("curve %.2f s, out %.2f s" % (len(r) / 60, len(y) / sr))


main()
