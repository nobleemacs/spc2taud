"""spclog.py — what a Super Famicom driver plays, read off the sound chip.

run() runs an .spc in spcemu.mjs and makes notes of its log: one from each key-on a voice
takes, with the registers it was struck with, its pitch and level as they move, and its place
on the driver's own sequence ticks. find_loop() says where the song comes round.
"""

import array
import bisect
import math
import os
import struct
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RATE = 32000
FREE = RATE // 100            # samples a tick, where no tempo was found
SETTLE = 48                   # samples: register writes this close together are one


class Unsupported(Exception):
    """A file that is none of ours, or whose driver cannot be followed; the message says which."""


def tags(b):
    """The ID666 tags, and the extended ones (xid6): title, game, artist, seconds, fade."""
    def text(x):
        return x.split(b'\0')[0].decode('cp1252', 'replace').strip()

    def num(x):
        return int(text(x)) if text(x).isdigit() else 0
    t = dict(title=text(b[0x2e:0x4e]), game=text(b[0x4e:0x6e]), artist=text(b[0xb1:0xd1]))
    t['seconds'], t['fade'] = num(b[0xa9:0xac]), num(b[0xac:0xb1]) / 1000.0
    at = 0x10208
    if b[0x10200:0x10204] == b'xid6':
        end = min(len(b), at + struct.unpack_from('<I', b, 0x10204)[0])
        while at + 4 <= end:
            i, kind, n = b[at], b[at + 1], struct.unpack_from('<H', b, at + 2)[0]
            at += 4
            if kind == 0:                                   # its two bytes were the value
                continue
            name = {1: 'title', 2: 'game', 3: 'artist'}.get(i)
            if name:
                t[name] = text(b[at:at + n])
            at += (n + 3) & ~3
    return t


class Note:
    """at, end, over: samples. tick, end_tick: the driver's. pitch [(sample, register)], level
    [(sample, left, right)], env [(sample, 0-$7FF)] (GAIN voices only) as they move while it is held.
    sample: the addresses its BRR starts at and loops to. gone: its KOFF, where a driver faded it out before
    that and `end` is where the fade begins (spc2taud.shapes)."""
    __slots__ = ('voice', 'at', 'tick', 'end', 'end_tick', 'srcn', 'sample', 'adsr', 'gain', 'noise', 'echo', 'pmon',
                 'pitch', 'level', 'env', 'let_go', 'over', 'gone', 'key', 'bends', 'curve', 'variant', 'vel')

    def __init__(self):
        self.pitch, self.level, self.env = [], [], []
        self.end = self.end_tick = self.over = self.let_go = self.gone = None


class Song:
    """notes, ticks [(sample, tempo)], and the DSP's own settings as they move (sample, value …)"""


def play(path, seconds):
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, 'log')
        r = subprocess.run(['node', os.path.join(HERE, 'spcemu.mjs'), path, '--seconds', str(seconds), '--log', log],
                           capture_output=True, text=True)
        if r.returncode:
            raise Unsupported(next((x for x in r.stderr.splitlines() if x.startswith('Error')), 'spcemu failed'))
        a = array.array('I')
        with open(log, 'rb') as f:
            a.frombytes(f.read())
    return [(a[i], a[i + 1] & 0xffff, a[i + 1] >> 16) for i in range(0, len(a), 2)]


def s8(x):
    return x - 256 if x > 127 else x


def put(curve, t, v):
    """A new value; two writes at once (a pitch's bytes, both sides) are one."""
    if len(curve) > 1 and t - curve[-1][0] <= SETTLE:
        curve[-1] = (curve[-1][0], *v)
    elif not curve or curve[-1][1:] != v:
        curve.append((t, *v))


def run(path, seconds):
    with open(path, 'rb') as f:
        b = f.read()
    if len(b) < 0x10180 or b[:27] != b'SNES-SPC700 Sound File Data':
        raise Unsupported('not an .spc file')
    events = play(path, seconds)
    s = Song()
    s.tags, s.ram, s.length = tags(b), b[0x100:0x10100], round(seconds * RATE)
    reg = bytearray(b[0x10100:0x10180])
    s.dir, s.dirs = reg[0x5d], {reg[0x5d]}

    def fir():
        return (tuple(s8(reg[i * 16 + 15]) for i in range(8)),)

    def pair(a):
        return s8(reg[a]), s8(reg[a + 16])
    s.ticks, s.notes = [], []
    s.mvol, s.evol = [(0, *pair(0x0c))], [(0, *pair(0x2c))]
    s.efb, s.edl, s.fir, s.flg = [(0, s8(reg[0x0d]))], [(0, reg[0x7d] & 15)], [(0, *fir())], [(0, reg[0x6c])]
    track = None
    held = [None] * 8                                       # the note a voice plays

    for t, w, x in events:
        if w < 0x80:
            reg[w] = x
            v, low = w >> 4, w & 15
            n = held[v] if v < 8 else None
            if low < 8:
                r = v * 16
                if n is None:
                    pass
                elif low < 2:
                    put(n.level, t, (s8(reg[r]), s8(reg[r + 1])))
                elif low < 4:
                    put(n.pitch, t, (reg[r + 2] | (reg[r + 3] & 63) << 8,))
                elif low > 4 and t - n.at <= SETTLE * 2:
                    n.adsr, n.gain = (reg[r + 5], reg[r + 6]), reg[r + 7]
            elif w == 0x3d:                                  # (some set it a moment after the key)
                for i in range(8):
                    if held[i] is not None and t - held[i].at <= RATE // 100:
                        held[i].noise = x >> i & 1
            elif w == 0x5c:
                for i in range(8):
                    if x >> i & 1 and held[i] is not None and held[i].end is None:
                        held[i].end = t
            elif w in (0x0c, 0x1c):
                put(s.mvol, t, pair(0x0c))
            elif w in (0x2c, 0x3c):
                put(s.evol, t, pair(0x2c))
            elif w == 0x0d:
                put(s.efb, t, (s8(x),))
            elif w == 0x7d:
                put(s.edl, t, (x & 15,))
            elif w == 0x5d:
                s.dirs.add(x)
            elif w == 0x6c:
                put(s.flg, t, (x,))
            elif low == 15:
                put(s.fir, t, fir())
        elif w < 0x88:
            v = w & 7
            r = v * 16
            if held[v] is not None and held[v].end is None:
                held[v].end = t
            n = held[v] = Note()
            n.voice, n.at, n.srcn = v, t, x
            n.adsr, n.gain = (reg[r + 5], reg[r + 6]), reg[r + 7]
            n.noise, n.echo = reg[0x3d] >> v & 1, reg[0x4d] >> v & 1
            n.pmon = v > 0 and reg[0x2d] >> v & 1
            n.level.append((t, s8(reg[r]), s8(reg[r + 1])))
            n.pitch.append((t, reg[r + 2] | (reg[r + 3] & 63) << 8))
            s.notes.append(n)
        elif w < 0x90:
            if held[w & 7] is not None:
                held[w & 7].let_go = x
        elif w < 0xa8:
            if held[w & 7] is not None and held[w & 7].over is None:
                held[w & 7].over = t
        elif 0xb0 <= w < 0xb8:
            if track is None:                                # Konami counts for each track: the first counts for all
                track = w
            if w == track:
                s.ticks.append((t, x))
        elif w < 0xc0:
            n = held[w & 7]
            if n is not None and n.end is None:
                n.env.append((t, x))
        elif w < 0xc8:
            held[w & 7].sample = (x, None)
        elif w < 0xd0:
            n = held[w & 7]
            if n is not None and n.end is None:              # (let go, it may run into the next note's number)
                n.sample = (n.sample[0], x)
    s.notes = sorted((x for n in s.notes for x in (struck_again(n) if not n.adsr[0] & 0x80 else [n])), key=lambda n: n.at)
    where = {}
    for n in s.notes:
        where.setdefault(n.srcn, set()).add(n.sample[0])
    s.dealt = any(len(v) > 1 for v in where.values())        # voices as they fall free, as Doom's driver has it
    on_ticks(s)
    return s


def struck_again(n):
    """A driver that shapes its notes by GAIN need not key a voice on again whose sample goes round:
    it lets the envelope fall and raises it once more (Doom's hi-hats, minutes on one key-on). A
    note for each time it rises from a tenth of where it had been, or less."""
    cuts, top, low = [], 0, None                             # [(where it is lowest, where it rises)]
    for i, (_t, x) in enumerate(n.env):
        if low is None:
            if x > top:
                top = x
            elif top > 160 and x <= top * 0.1:
                low = i
        elif x <= n.env[low][1]:
            low = i
        elif x > max(2 * n.env[low][1], top * 0.2):
            cuts.append((low, i))
            top, low = x, None
    if not cuts:
        return [n]
    out, env, pitch, level = [], n.env, n.pitch, n.level
    starts = [0] + [i for _low, i in cuts]
    for k, i in enumerate(starts):
        m = Note()
        for x in ('voice', 'srcn', 'sample', 'adsr', 'gain', 'noise', 'echo', 'pmon', 'end', 'over', 'let_go'):
            setattr(m, x, getattr(n, x))
        m.at = n.at if k == 0 else env[i][0]
        if k < len(cuts):
            m.end = env[cuts[k][0]][0]
        m.env = env[i:cuts[k][0]] if k < len(cuts) else env[i:]
        upto = env[starts[k + 1]][0] if k < len(cuts) else math.inf
        for curve, mine in ((pitch, m.pitch), (level, m.level)):
            first = bisect.bisect_right(curve, (m.at, math.inf))
            mine.append((m.at, *curve[max(0, first - 1)][1:]))
            mine.extend(curve[first:bisect.bisect_left(curve, (upto,))])
        out.append(m)
    return out


# ── the sequence's own time ──────────────────────────────────────────────────
def timer(s):
    """→ (how far the ticks are off what their tempo says, seconds between two of the driver's
    looks at it): timer 0's target (Doom: timer 1's) in 8000ths of a second."""
    t, tempo = [at for at, _x in s.ticks], [x for _at, x in s.ticks]
    got = (t[-1] - t[0]) / RATE
    best = None
    for c in (s.ram[0xfa] or 256, s.ram[0xfb] or 256):
        want = sum(c / 8000.0 * (256.0 / x if x else 1.0) for x in tempo[:-1])
        off = abs(want / got - 1)
        if best is None or off < best[0]:
            best = (off, c / 8000.0)
    return best


def on_ticks(s):
    """Every note's place in ticks. A driver works out a tick's notes and strikes them some
    milliseconds on, on its next round; the shortest that takes is taken off."""
    s.free = len(s.ticks) < 8 or timer(s)[0] > 0.05
    if s.free:                                               # a driver of its own: 100 ticks a second will do
        s.ticks = [(t, 1) for t in range(0, s.length, FREE)]
        s.timer = FREE / RATE / 256.0
    else:
        s.timer = timer(s)[1]
    # what was struck as the picture was taken sounds before the driver's first tick: on one before it
    first = s.timer * (256.0 / s.ticks[0][1] if s.ticks[0][1] else 1.0)
    s.ticks.insert(0, (s.ticks[0][0] - round(first * RATE), s.ticks[0][1]))
    s.at = at = [t for t, _x in s.ticks]
    s.tempo_at = [x for _t, x in s.ticks]
    tempo_map(s)
    late = sorted(n.at - at[bisect.bisect_right(at, n.at) - 1] for n in s.notes if n.at >= at[1])
    s.late = late[len(late) // 50] if late else 0
    for n in s.notes:
        n.tick = tick_of(s, n.at)
        n.end_tick = None if n.end is None else max(n.tick, tick_of(s, n.end))


def tick_of(s, t):
    return max(0, bisect.bisect_right(s.at, t - s.late + 8) - 1)


def place(s, t):
    """A moment as a tick and its fraction."""
    at, t = s.at, t - s.late
    i = bisect.bisect_right(at, t) - 1
    if i < 0:
        return 0.0
    j = min(i, len(at) - 2)
    return i + min(0.999, (t - at[i]) / max(1, at[j + 1] - at[j]))


def tempo_map(s):
    """→ s.took: the seconds of each tick. As long as they really took, not as the tempo says: a
    driver adds the tempo times the rounds its timer made since it last looked, and keeps a byte of the
    product, so where a busy moment makes it look late that runs over and a tick is lost (0.5 % in
    many songs, a third in Super Mario World's fortress, in a hurry). A tempo that holds is taken on the mean of
    all its ticks; while it moves, twelve ticks at a time."""
    n = len(s.at)
    if s.free:
        s.took = [FREE / RATE] * n
        return
    whole, count = {}, {}
    for i in range(1, n - 1):
        if s.tempo_at[i] == s.tempo_at[i + 1]:
            whole[s.tempo_at[i]] = whole.get(s.tempo_at[i], 0) + s.at[i + 1] - s.at[i]
            count[s.tempo_at[i]] = count.get(s.tempo_at[i], 0) + 1
    long = {x: whole[x] / count[x] / RATE for x in count if count[x] >= 48}
    s.took = [long.get(x) for x in s.tempo_at]
    i = 0
    while i < n:
        if s.took[i] is not None:
            i += 1
            continue
        j = i
        while j < n and j < i + 12 and s.took[j] is None:
            j += 1
        a, b = max(i, 1), min(j, n - 1)                      # (the first tick is ours, not the driver's)
        real = (s.at[b] - s.at[a]) / (b - a) / RATE if b - a >= 4 else \
            s.timer * (256.0 / s.tempo_at[i] if s.tempo_at[i] else 1.0)
        s.took[i:j] = [real] * (j - i)
        i = j


# ── where it comes round ─────────────────────────────────────────────────────
def at_time(curve, t):
    """The entry of a curve [(t, …)…] in force at t."""
    return curve[max(0, bisect.bisect_right(curve, (t, math.inf)) - 1)]


def level_db(n, s):
    _t, l, r = n.level[0]
    _t, ml, mr = at_time(s.mvol, n.at)
    return 10.0 * math.log10(((l * ml) ** 2 + (r * mr) ** 2) / 32768.0 + 1e-3)


def alike(a, b, s):
    """The same note, as far as anybody hears."""
    if a.sample[0] != b.sample[0] or a.adsr != b.adsr or a.echo != b.echo or a.noise != b.noise:
        return False
    if not a.noise and abs(math.log2(max(1, a.pitch[0][1]) / max(1, b.pitch[0][1]))) > 0.004:
        return False
    if abs(level_db(a, s) - level_db(b, s)) > 1.0:
        return False
    return a.end_tick is None or b.end_tick is None or abs((a.end_tick - a.tick) - (b.end_tick - b.tick)) <= 1


def find_loop(s):
    """→ (first tick, last tick) of the shortest writing of the song whose end leads back into
    its loop, or None. A period counts where everything from some tick on comes again a period
    later, down to the levels, for as long as there is anything to compare."""
    notes = [n for n in s.notes if n.at >= s.at[0]]
    if len(notes) < 4:
        return None
    last = tick_of(s, s.length) - 2
    played = max(n.tick for n in notes)
    where, kinds, votes = {}, {}, {}
    for n in notes:
        where.setdefault(n.tick, []).append(n)
        kinds.setdefault((n.sample[0], n.pitch[0][1] >> 2), []).append(n.tick)
    # the distances between equal notes, from the end of the run back
    for ts in kinds.values():
        ts = ts[-60:]
        for i in range(len(ts) - 1, max(-1, len(ts) - 6), -1):
            for j in range(i):
                votes[ts[i] - ts[j]] = votes.get(ts[i] - ts[j], 0) + 1 / len(ts)

    def twin(n, by):
        """The same note `by` ticks away; on another voice, where a driver deals them out as they fall free."""
        for k in (0, -1, 1):
            for m in where.get(n.tick + by + k, ()):
                if alike(m, n, s):
                    return m
        return None
    order = sorted(notes, key=lambda n: -n.tick)
    slack = 1.5 / s.took[-1]      # a second and a half, in ticks
    best = None
    for p in sorted((p for p in votes if p >= 16), key=lambda p: (-votes[p], p))[:1500]:
        if best and p >= best[0]:
            continue
        first = same = 0
        for n in order:                                     # back from the end, to a note that was not there before
            if n.tick > last or n.tick < p:
                continue
            m = twin(n, -p)
            if m is None:
                first = n.tick - p + 1
                break
            same += 1
        for n in order:                                     # and every note must come again
            if first <= n.tick <= last - p - 1 and twin(n, p) is None:
                first = n.tick + 1
                break
        overlap = last - p - first                          # how much of it was heard twice
        if same < 6 or overlap < max(p * 0.25, slack) or played + p < last:   # (silence is no loop)
            continue
        if best is None or first + p < best[0]:
            best = (first + p, first, p)
    if s.dealt:
        near = nearly(s, order, votes, twin, last)
        if near and (best is None or near[0] < best[0] * 0.8):
            best = near
    return None if best is None else (best[1], best[0])


def nearly(s, order, votes, twin, last):
    """→ (last tick, first tick, period) where most comes round: with more parts than voices, no two
    passes lose the same notes."""
    tried = []
    for p in sorted((p for p in votes if p >= 256), key=lambda p: (-votes[p], p))[:400]:
        back = [n for n in order if last - max(p, last // 4) < n.tick <= last and n.tick >= p][::3]
        if len(back) >= 40:
            tried.append((sum(twin(n, -p) is not None for n in back) / len(back), p))
    most = max(tried, default=(0, 0))[0]
    if most < 0.78:                                          # (the right one: 0.84 to 0.96 in Doom; shorter ones to 0.73)
        return None
    p = min(p for part, p in tried if part >= max(0.78, most - 0.12))
    p = max((x for x in tried if abs(x[1] - p) <= 3))[1]     # (a tick beside it does nearly as well)
    first, run = 0, []
    for n in order:                                          # back until one in two has no twin any more
        if n.tick < p:
            break
        run = run[-39:] + [twin(n, -p) is not None]
        if len(run) == 40 and sum(run) < 20:
            first = n.tick - p
            break
    return first + p, first, p
