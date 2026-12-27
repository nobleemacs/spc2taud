#!/usr/bin/env python3
"""spc2taud.py — Super Famicom / SNES music (.spc) to Taud. EXPERIMENTAL, out of tree.

Usage:
    python3 spc2taud.py song.spc [out.taud] [--seconds S] [--no-echo] [-v]
                        [-- midi2taud options…]
    python3 spc2taud.py some_dir/ [out_dir/] [--jobs N]        # every .spc in it
    python3 spc2taud.py game.rsn [out_dir/]                    # every .spc in the archive (needs 7z)
    python3 spc2taud.py song.spc --list                        # what it plays, and with what

An .spc is the sound unit's memory at one moment: the game's own sound driver, its samples and
its music, in whatever format that game's makers thought of. So the driver is run (spcemu.mjs:
an SPC700 and an S-DSP), and the song is read off what it writes to the sound chip (spclog.py):
which sample each of the eight voices strikes, when, how high, how loud, with what envelope. The
driver's own tempo counter gives the rows. The samples become a SoundFont (spcbank.py), and
midi2taud.py, the in-tree converter, unmodified on disk, makes a .taud of the two; addecho.mjs
adds the chip's echo. The .sf2 is kept beside the .taud.

What carries over: notes and lengths, every voice on a lane of its own, samples with their loops,
ADSR and GAIN envelopes, levels and pan, slides, vibrato and legato, tempo and its changes, loops,
the echo (delay, feedback, level, the filter's cut), the chip's Gaussian interpolation. What does
not: a side turned upside down (its level is kept), pitch modulation from voice to voice, an echo
that is changed during the song. README.md says how well it does, and why it is as it is.
"""

import argparse
import bisect
import contextlib
import io
import math
import os
import struct
import subprocess
import sys
import tempfile
import types
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import drvenv                                                       # noqa: E402
import spcbank                                                      # noqa: E402
import spcbend                                                      # noqa: E402
import spclog                                                       # noqa: E402
from spclog import Unsupported, RATE, at_time                       # noqa: E402

CONVERTERS = os.path.normpath(os.path.join(HERE, '..', '..', 'microtone-worker', 'vendor', 'converters'))
BEAT = 24                    # sequence ticks a beat: N-SPC's quarter note
SUB = 8                      # MIDI ticks a sequence tick
CHANNEL = [0, 1, 2, 3, 4, 5, 6, 7]


def load_midi2taud():
    """midi2taud.py as a module, with two lines changed: the song's flags say the SNES's Gaussian
    interpolation, and the pitch of a held note is spcbend.py's work."""
    path = os.path.join(CONVERTERS, 'midi2taud.py')
    with open(path, encoding='utf-8') as f:
        src = f.read()
    for old, new in (('flags_byte=0x00,', 'flags_byte=0x10,'),   # rrr = 4 (Taud File Format §4.1)
                     ('    seg_count = 0\n', '    seg_count = bends(cells, notes, song, speed, shift_ft)\n')):
        if src.count(old) != 1:
            sys.exit(f'error: midi2taud.py changed: it has no {old!r}')
        src = src.replace(old, new)
    if CONVERTERS not in sys.path:
        sys.path.insert(0, CONVERTERS)
    mod = types.ModuleType('midi2taud')
    mod.__file__ = path
    sys.modules['midi2taud'] = mod
    exec(compile(src, path, 'exec'), mod.__dict__)
    mod.envs = drvenv.install(mod)
    return mod


# ── levels ───────────────────────────────────────────────────────────────────
def loudness(n, s):
    """A note's level (1: both sides full) and its place from left to right (0…1) as they
    move: [(sample, level, place)]. The master volume is in it."""
    out = []
    end = n.end if n.end is not None else s.length
    times = sorted({n.at} | {t for t, *_ in n.level} | {t for t, *_ in s.mvol if n.at < t < end})
    for t in times:
        _t, l, r = at_time(n.level, t)
        _t, ml, mr = at_time(s.mvol, t)
        l, r = abs(l * ml) / 16384.0, abs(r * mr) / 16384.0
        v = math.sqrt((l * l + r * r) / 2.0)
        where = math.atan2(r, l) / (math.pi / 2) if v > 0 else (out[-1][2] if out else 0.5)
        if not out or out[-1][1:] != (v, where):
            out.append((t, v, where))
    return out


# ── instruments ──────────────────────────────────────────────────────────────
def gain_curve(n, s):
    """The envelope a driver drew by GAIN: levels 0…1 a frame, for as long as it was held."""
    end = n.end if n.end is not None else s.length
    frames = max(1, (end - n.at) // spcbank.FRAME)
    out, k, v = [], 0, 0
    for i in range(min(frames, 10000)):
        t = n.at + (i + 0.5) * spcbank.FRAME
        while k < len(n.env) and n.env[k][0] <= t:
            v = n.env[k][1]
            k += 1
        out.append(v / spcbank.FULL)
    return out


def apart(a, b):
    """The mean distance of two envelopes in dB, each from its own top, over the shorter."""
    n = min(len(a), len(b))
    ta, tb = max(a[:n]), max(b[:n])
    if ta <= 0 or tb <= 0:
        return 0.0 if ta == tb else 99.0
    idx = range(n) if n <= 60 else [int(i * n / 60) for i in range(60)]
    return sum(abs(20 * math.log10(max(a[i] / ta, 0.012) / max(b[i] / tb, 0.012))) for i in idx) / len(idx)


def split(c):
    """Where a driver that ends its notes by GAIN begins to: it lets the envelope fall and gives
    the voice its KOFF once that is silent. → the frame, or None where it is loud to the end."""
    top = max(c)
    last = next((i for i in range(len(c) - 1, -1, -1) if c[i] > top * 0.02), 0)
    if top <= 0 or c[-1] > top * 0.12 or last < 4:
        return None
    w = 10                                                   # frames a slope is taken over: 20 ms, Doom's tick
    end = min(last + 1, len(c) - 1)                          # (with the drop to nothing itself in it)
    fall = lambda i: c[max(0, i - w)] - c[i]
    steep = max(fall(i) for i in range(max(1, last - 40), end + 1))
    if steep <= 0:
        return None
    i = end
    while i > w and fall(i) >= steep * 0.4:
        i -= 1
    i = max(1, i - w + 1)
    while i < last and c[i] >= c[i - 1]:
        i += 1
    return i


def shapes(notes, s):
    """GAIN notes sorted into instruments: → {id(note): ((held levels, the level it stays at,
    release), how loud the note is in that, a word for the name)}. First by how the envelope goes while it is
    held, then by the level it is let go at (drvenv.group). A note's end moves to where its fall begins."""
    curves, falls = {}, {}
    for n in notes:
        c = gain_curve(n, s)
        r = split(c) if n.end is not None else None
        if r is not None:
            n.gone, n.end = n.end, n.at + r * spcbank.FRAME
            n.end_tick = max(n.tick, spclog.tick_of(s, n.end))
            falls[id(n)] = [v / (c[r - 1] or 1.0) for v in c[r:]]
            c = c[:r]
        curves[id(n)] = c
    groups, members = [], []
    for n in sorted(notes, key=lambda n: -len(curves[id(n)])):
        c = curves[id(n)]
        near = min(((apart(c, g), i) for i, g in enumerate(groups)), default=(99.0, -1))
        if near[0] > 1.5 and (len(groups) < 8 or near[0] > 12):
            groups.append(c)
            members.append([])
            near = (0.0, len(groups) - 1)
        members[near[1]].append(n)
    out = {}
    for g, mine in zip(groups, members):
        top = max(g) or 1.0
        held = [v / top for v in g]
        while len(held) > 1 and held[-1] == held[-2]:
            held.pop()
        gain, at = {}, []
        for n in mine:
            c = curves[id(n)]
            m = min(len(c), len(g))
            reach = max(g[:m]) / top
            gain[id(n)] = max(c[:m]) / reach if reach > 0 else max(c)
            i = min(len(c), len(held)) - 1
            at.append((0, held[i], held[i] < 0.9 and held[i] >= max(held[:i + 1]), n.end is not None))
        sets, of = drvenv.group(at)
        made = {}
        for x in sets:
            level, rising = x.at(0)
            h, stays = drvenv.held_until(held, held[-1], level, rising)
            ends = sorted((falls[id(n)] for n, y in zip(mine, of) if y is x and id(n) in falls), key=len)
            made[id(x)] = ((tuple(h), stays, tuple(ends[len(ends) // 2]) if ends else None), x.suffix)
        for n, x in zip(mine, of):
            out[id(n)] = (made[id(x)][0], gain[id(n)], made[id(x)][1])
    return out


def middle(turns):
    """The middle of fractions of a semitone that go round at 1."""
    x, y = sum(math.cos(2 * math.pi * t) for t in turns), sum(math.sin(2 * math.pi * t) for t in turns)
    return math.atan2(y, x) / (2 * math.pi)


def semis(p):
    return 12.0 * math.log2(max(1, p) / 4096.0)


def instruments(s, notes):
    """Sorts the notes into presets: sample, envelope, echo or none. → (presets, samples)"""
    samples, sample_at, presets = [], {}, []
    loops = {}
    for n in notes:                                          # one start with more than one loop: the commonest
        c = loops.setdefault(n.sample[0], {})
        c[n.sample[1]] = c.get(n.sample[1], 0) + 1
    for n in notes:
        n.sample = (n.sample[0], max(loops[n.sample[0]], key=loops[n.sample[0]].get))
    drawn = {}
    for src in {(n.sample, n.noise) for n in notes if not n.adsr[0] & 0x80}:
        drawn.update(shapes([n for n in notes if (n.sample, n.noise) == src and not n.adsr[0] & 0x80], s))
    # how high a sample is, as the driver has it (0: it does not say)
    tuned = spcbank.tunings(s.ram, sorted({(n.srcn, *n.adsr) for n in notes if any(n.adsr) and not n.noise}))
    by_number = {p[0]: key for p, key in tuned.items()}
    curves = {}
    by = {}
    for n in notes:
        if n.noise:
            n_src = ('noise', at_time(s.flg, n.at + 64)[1] & 31, 60.0)
        else:
            n_src = ('brr', n.sample, tuned.get((n.srcn, *n.adsr), by_number.get(n.srcn, 0.0)))
        if n.adsr[0] & 0x80:
            if n.adsr not in curves:
                held, sus = spcbank.adsr(*n.adsr)
                curves[n.adsr] = (tuple(held), sus, None)
            env, gain, word = curves[n.adsr], 1.0, '%02X%02X' % n.adsr
        else:
            env, gain, word = drawn[id(n)]
            word = 'gain' + word
        by.setdefault((n_src, env, n.echo), []).append((n, gain, word))
    # a sample's place on the keyboard: the same for every preset of it
    placed, quiet, had = {}, {}, {}
    # a sample goes by its number, or where one number is many samples (Doom's), by its address
    many = {}
    for n in notes:
        many.setdefault(n.srcn, set()).add(n.sample)
    plain = all(len(v) == 1 for v in many.values())
    called = {n.sample: f'BRR {n.srcn:02X}' if plain else f'BRR @{n.sample[0]:04X}' for n in notes}
    for src in {k[0] for k in by}:
        kind, num, note = src
        mine = [n for k, v in by.items() if k[0] == src for n, _g, _w in v]
        if kind == 'noise':
            pcm = spcbank.noise(num)
            loop = (0, len(pcm))
        else:
            pcm, loop = spcbank.decode(s.ram, *num)
            note = note or spcbank.pitch_of(pcm, loop)
        if (kind, num) in had:                               # (one sample at two tunings)
            sample_at[src] = had[kind, num]
        else:
            sample_at[src] = had[kind, num] = len(samples)
        pcm, up = spcbank.full(pcm)
        for n, *_ in [x for k, v in by.items() if k[0] == src for x in v]:
            quiet[id(n)] = 1.0 / up
        if sample_at[src] == len(samples):
            samples.append(spcbank.Sample(f'noise {num}' if kind == 'noise' else called[num], pcm, loop))
        if kind == 'noise':
            placed[src] = (60, 0.0, 60.0)
            continue
        pitches = [semis(n.pitch[0][1]) for n in mine]
        if note is None:                                    # a drum: its commonest pitch is middle C
            counts = {}
            for p in pitches:
                counts[round(p, 1)] = counts.get(round(p, 1), 0) + 1
            note = 60.0 - max(counts, key=counts.get)
        off = middle([note + p for p in pitches])           # how far all its notes lie beside the keys
        top, low = max(pitches) + note - off, min(pitches) + note - off
        shift = 0
        while top + shift > 126:
            shift -= 12
        while low + shift < 1 and top + shift < 114:
            shift += 12
        root = note - off + shift                           # the key that plays the sample as it is
        placed[src] = (round(root), root - round(root), root)
    order = sorted(by, key=lambda k: (k[0], k[2], -len(by[k])))
    names = {}
    for i, k in enumerate(order):
        src, env, echo = k
        root, frac, exact = placed[src]
        word = by[k][0][2]
        name = f"{samples[sample_at[src]].name} {word}"
        names[name] = names.get(name, 0) + 1
        if names[name] > 1:
            name += f' {names[name]}'
        if echo:
            name += ' echo'
        presets.append(spcbank.Preset(name=name, bank=i // 128, prog=i % 128, sample=sample_at[src],
                                      root=max(0, min(127, root)), semis=max(0, min(127, root)) - root,
                                      cents=round(-100 * frac), env=env))
        for n, gain, _w in by[k]:
            n.variant, n.vel = i, gain * quiet[id(n)]
            if n.noise:
                n.key, n.bends = 60, [(n.at, 0.0)]
                continue
            n.key = max(1, min(126, round(semis(n.pitch[0][1]) + exact)))
            n.bends = [(t, semis(p) + exact - n.key) for t, p in n.pitch]
    return presets, samples


# ── the song ─────────────────────────────────────────────────────────────────
def pick_loop(s, loop, notes):
    """The loop found can start anywhere from its first tick on: at the bar the fewest notes
    are held over, counted from the song's first note."""
    if loop is None:
        return None
    first, last = loop
    p = last - first
    zero = min(n.tick for n in notes)
    held = lambda at: sum(1 for n in notes if n.tick < at and (n.end_tick is None or n.end_tick > at))
    best = None
    for unit in (BEAT * 4, BEAT, 6, 3, 1):
        k = math.ceil((first - zero) / unit)
        spots = [zero + (k + i) * unit for i in range(4) if (k + i) * unit < (first - zero) + max(1, p)]
        if spots and (best is None or min(held(x) for x in spots) < best[0]):
            at = min(spots, key=lambda x: (held(x), x))
            best = (held(at), at)
        if best and best[0] == 0:
            break
    return best[1], best[1] + p


def bend_curves(s, notes, zero):
    """Each note's pitch as it moves, from its strike to its KOFF: n.curve, [(sequence ticks from `zero`, note
    word)]. Many drivers write the next note's pitch a moment before that: it is not its own."""
    for n in notes:
        stop = math.inf if n.end is None else spclog.place(s, n.gone or n.end) - 0.25
        held = [x for x in n.bends if x[0] == n.bends[0][0] or spclog.place(s, x[0]) < stop]
        n.curve = []
        for t, b in held:
            at, p = max(n.tick - zero, spclog.place(s, t) - zero), spcbend.word(n.key + b)
            if n.curve and n.curve[-1][0] == at:
                n.curve.pop()
            if not n.curve or n.curve[-1][1] != p:
                n.curve.append((at, p))


def moves_until(s, n, end):
    """The sequence tick, with its fraction, that a note's pitch matters until."""
    return max(n.tick + 1 / 3, min(end, end if n.end is None else spclog.place(s, n.gone or n.end)))


def grid(s, notes, loop, zero, end):
    """→ (rows a beat, ticks a row, Taud ticks a sequence tick, sequence ticks a beat).

    A row is 6 sequence ticks (a 16th), or 3 where more than one note in twenty falls between; a sequence tick
    is one Taud tick, or two or three where that brings a whole BPM nearer. The bends may want it finer, never
    coarser: 3 for 6, and 2 or 1 in a jingle or a sound effect, where a few hundred rows are no matter; or more
    ticks, where the tempo is as good. Then the cheapest is taken: a cent that the pitch is out on the mean of all
    the notes' time (spcbend.error), 800 rows more to scroll through, two more ticks a sequence tick, or a
    thousandth of the tempo, are 1 each."""
    span = {}
    for t in s.took[zero:loop[1] if loop else None]:
        span[t] = span.get(t, 0) + 1
    total = sum(span.values())

    def off(k):
        e = 0.0
        for t, c in span.items():
            bpm = 2.5 * k / t
            e += c / total * (abs(round(bpm) / bpm - 1) if 25 <= bpm <= 1048 else 1.0)
        return e
    lasts = lambda n: moves_until(s, n, end) - n.tick
    moving = {}                                              # equal notes are looked at once
    for n in notes:
        if len(n.curve) > 1:
            at = n.tick - zero
            key = (at % 6, round(lasts(n), 1), tuple((round(x - at, 1), round(p / 4)) for x, p in n.curve))
            moving.setdefault(key, [n, 0])[1] += 1
    played = sum(lasts(n) for n in notes)

    def out(r, k):
        return sum(many * spcbend.error([(x * k, p) for x, p in n.curve], (n.tick - zero) * k, (n.tick - zero) * k + max(1, round(lasts(n) * k)), r * k, k) / k
                   for n, many in moving.values()) / played
    between = sum(1 for n in notes if (n.tick - zero) % 6) / len(notes)
    fits = lambda r: loop is None or not ((loop[1] - loop[0]) % r or (loop[0] - zero) % r)
    k0 = min((1, 2, 3), key=lambda k: off(k) + 0.0005 * (k - 1))
    r0 = 6 if between <= 0.05 and fits(6) and 6 * k0 <= 15 else 3
    rows = [r0] + ([3] if r0 == 6 else []) + [r for r in (2, 1) if (end - zero) / r <= 512 and fits(r)]
    ticks = [k for k in range(k0, 7) if off(k) <= off(k0) + 0.0005]
    choice = [(1000 * off(k) + (k - 1) / 2 + (end - zero) / r / 800 + out(r, k), r, k)
              for r in rows for k in ticks if 2 <= r * k <= 15]
    _cost, r, k = min(choice)
    beat = BEAT if r > 2 else 8 * r                          # (midi2taud wants a power of two of rows to a beat)
    return beat // r, r * k, k, beat


def build_events(s, notes, loop, end, title, beat, zero):
    """→ midi2taud's events. Voice v is channel v; time counts from tick `zero`, the song's first note. The
    bends are not in them (spcbend.py)."""
    ev = []

    def pos(t):
        return (spclog.place(s, t) - zero) * SUB

    def put(at, order, e):
        ev.append((max(0, round(at)), order, e))
    put(0, 0, ('title', title))
    last = None
    for i in range(zero, min(len(s.took), end + 1)):
        if last is None or abs(s.took[i] / last - 1) > 0.002:
            last = s.took[i]
            put((i - zero) * SUB, 0, ('tempo', 60.0 / (beat * last)))
    if loop:
        put((loop[0] - zero) * SUB, 0, ('loopstart',))
        put((loop[1] - zero) * SUB, 0, ('loopend',))

    loud = {id(n): [(t, v * n.vel, w) for t, v, w in loudness(n, s)] for n in notes}
    top = max(v for c in loud.values() for _t, v, _w in c) or 1.0
    for v in range(8):
        mine = sorted((n for n in notes if n.voice == v), key=lambda n: n.at)
        if not mine:
            continue
        ch = CHANNEL[v]
        put(0, 1, ('cc', ch, 7, 127))
        now = {}

        def say(at, what, val):
            if now.get(what) != val:
                now[what] = val
                put(at, 1, ('cc', ch, what, val))
        for i, n in enumerate(mine):
            start = (n.tick - zero) * SUB
            stop = max(start + 1, min((end - zero) * SUB, pos(n.end) if n.end is not None else math.inf))
            if i + 1 < len(mine):
                stop = min(stop, max(start + 1, (mine[i + 1].tick - zero) * SUB))
            peak = max(x for _t, x, _w in loud[id(n)])
            if peak <= 0:
                continue
            for t, x, w in loud[id(n)]:
                at = start if t <= n.at else max(start, pos(t))
                if at >= stop and t > n.at:
                    break
                say(at, 11, max(1, round(127 * math.sqrt(x / peak))) if x > 0 else 0)
                say(at, 10, round(127 * w))
            bank, prog = n.variant // 128, n.variant % 128
            if now.get('prog') != n.variant:
                now['prog'] = n.variant
                put(start, 2, ('cc', ch, 0, bank))
                put(start, 2, ('prog', ch, prog))
            put(start, 2, ('on', ch, n.key, max(1, min(127, round(127 * math.sqrt(peak / top))))))
            put(stop, 0, ('off', ch, n.key))
    put((end - zero) * SUB, 3, ('eot',))
    ev.sort(key=lambda e: (e[0], e[1]))
    return [(t, i, e) for i, (t, _o, e) in enumerate(ev)], top


def echo_of(s, notes):
    """The echo most of the echoing notes were played into: (seconds, feedback, level, highest Hz)
    or None."""
    wet = [n for n in notes if n.echo]
    if not wet:
        return None
    kinds = {}
    for n in wet:
        t = n.at + 64
        evl, evr = at_time(s.evol, t)[1:]
        ml, mr = at_time(s.mvol, t)[1:]
        main = math.sqrt((ml * ml + mr * mr) / 2.0)
        if at_time(s.flg, t)[1] & 0x20 or main == 0:
            k = (0, 0, 0, None)
        else:
            k = (at_time(s.edl, t)[1], at_time(s.efb, t)[1], round(math.sqrt((evl * evl + evr * evr) / 2.0) / main, 2), at_time(s.fir, t)[1])
        kinds[k] = kinds.get(k, 0) + 1
    edl, efb, level, fir = max(kinds, key=kinds.get)
    if level <= 0 or fir is None:
        return None

    def gain(hz):
        z = [(c / 128.0, -2 * math.pi * hz * i / RATE) for i, c in enumerate(fir)]
        return math.hypot(sum(c * math.cos(a) for c, a in z), sum(c * math.sin(a) for c, a in z))
    low = max(gain(h) for h in (100, 200, 400, 800))
    cut = next((h for h in range(500, 15000, 100) if gain(h) < low * 0.707), 15000)
    # the filter's own delay (its middle, in samples: coefficient 0 has waited longest) is part of every
    # round; Taud's filter has one too, on the rounds after the first
    late = sum(c * (7 - i) for i, c in enumerate(fir)) / sum(fir) if abs(sum(fir)) > 16 else 0.0
    late = max(0.0, min(7.0, late)) / RATE - 0.5 * math.sqrt(2) / (2 * math.pi * cut)
    return max(edl * 0.016 + late, 0.0005), max(-0.98, min(0.98, efb / 128.0 * low)), min(2.0, level * low), cut


def convert(path, out, args, m2t=None):
    """A file → out. True where there was something to write."""
    with open(path, 'rb') as f:
        t = spclog.tags(f.read())
    secs = args.seconds or max(30.0, t['seconds'] + t['fade'] + 12)
    s = spclog.run(path, secs)
    loop = spclog.find_loop(s)
    playing = lambda: s.notes and max(n.at for n in s.notes) > s.length - 8 * RATE
    if loop is None and not args.seconds and playing():
        s = spclog.run(path, min(900.0, secs * 3))           # (the tag was short of two rounds)
        loop = spclog.find_loop(s)
    name = os.path.basename(path)
    title = t['title'] or os.path.splitext(name)[0]
    notes = [n for n in s.notes if any(l or r for _t, l, r in n.level)
             and (n.adsr[0] & 0x80 or any(x for _t, x in n.env))]          # (Doom keys every voice on, silent)
    if args.solo_voice is not None:                          # debugging: one voice alone
        whole = notes
        notes = [n for n in notes if n.voice == args.solo_voice]
    if not notes:
        print(f'{name}: {title}: nothing to convert')
        return False
    zero_notes = whole if args.solo_voice is not None else notes
    loop = pick_loop(s, loop, zero_notes)
    if loop:
        end = loop[1]
    else:
        end = max(n.end_tick if n.end_tick is not None else spclog.tick_of(s, n.over or s.length) for n in notes) + 24
        if playing():
            end = min(end, len(s.tempo_at) - 1)
    notes = [n for n in notes if n.tick < end]
    for n in notes:
        if n.end_tick is not None and n.end_tick > end:
            n.end_tick = end
    game = f" ({t['game']})" if t['game'] else ''
    print(f"{name}: {title}{game}: {len(notes)} notes on {len({n.voice for n in notes})} voices, "
          + (f'loop {loop[0]}–{loop[1]}' if loop else 'no loop')
          + (', no tempo of its driver found: on a grid of 10 ms' if s.free else ''))
    if args.verbose or args.list:
        used = {}
        for n in notes:
            used.setdefault(('noise' if n.noise else f'{n.srcn:02X} @{n.sample[0]:04X}', '%02X%02X' % n.adsr if n.adsr[0] & 0x80 else 'GAIN', n.echo), []).append(n)
        for (src, env, echo), ns in sorted(used.items()):
            print(f"    sample {src}  {env}  {'echo' if echo else '    '}  {len(ns):5d} notes, voices {''.join(str(v) for v in sorted({n.voice for n in ns}))}")
    if args.list:
        return True
    if any(n.pmon for n in notes):
        print('  warning: pitch modulation from voice to voice is not carried')
    if any(l * r < 0 for n in notes for _t, l, r in n.level):
        print('  warning: a side turned upside down (surround) sounds as it would the right way up')

    presets, samples = instruments(s, notes)
    zero = min(n.tick for n in zero_notes)
    bend_curves(s, notes, zero)
    rpb, speed, k, beat = grid(s, notes, loop, zero, end)
    merged, top = build_events(s, notes, loop, end, title, beat, zero)
    stem = os.path.splitext(out)[0]
    spcbank.build_sf2(stem + '.sf2', presets, samples, title, f"spc2taud: {t['game']}")
    if m2t is None:
        m2t = load_midi2taud()
    m2t.parse_midi = lambda _p: (('ppq', beat * SUB), merged, {CHANNEL[v]: f'Voice {v}' for v in range(8)})
    curves = {(CHANNEL[n.voice], (n.tick - zero) * k): ([(x * k, p) for x, p in n.curve], round((moves_until(s, n, end) - zero) * k))
              for n in notes}
    m2t.bends = lambda *a: spcbend.place(m2t, *a, curves, k)
    m2t.envs.clear()
    argv = sys.argv
    opts = [] if '--rpb' in args.rest or '--speed' in args.rest else ['--rpb', str(rpb), '--speed', str(speed)]
    if '--mixingvol' not in args.rest:
        # the loudest note is at full volume in the cells: the song's own level goes here
        opts += ['--mixingvol', str(max(1, min(255, round(MIX * top))))]
    echo = echo_of(s, notes) if args.echo else None
    with tempfile.TemporaryDirectory() as tmp:
        own, made = os.path.join(tmp, 's.sf2'), os.path.join(tmp, 's.taud')
        spcbank.build_sf2(own, presets, samples, title, 'spc2taud', envs=m2t.envs)
        sys.argv = ['midi2taud', stem + '.mid', own, made] + opts + (['-v'] if args.verbose else []) + args.rest
        try:
            with contextlib.redirect_stdout(sys.stdout if args.verbose else io.StringIO()):
                m2t.main()
        finally:
            sys.argv = argv
        if echo:
            sec, fb, level, cut = echo
            r = subprocess.run(['node', os.path.join(HERE, 'addecho.mjs'), made, out, *(f'{x:.6f}' for x in (level, sec, fb, cut))],
                               capture_output=True, text=True)
            if r.returncode:
                print('  warning: no echo:', (r.stderr.strip().splitlines() or ['addecho.mjs failed'])[-1])
                echo = None
            elif r.stdout.strip():
                print(r.stdout.rstrip())
        if not echo:
            with open(made, 'rb') as f, open(out, 'wb') as g:
                g.write(f.read())
    print(f'  wrote {out} ({len(presets)} instruments, {len(samples)} samples)')
    return True


MIX = 340.0                  # midi2taud's mixing volume for a note at the chip's full level


# ── many at once ─────────────────────────────────────────────────────────────
_M2T = {}


def one_of_many(job):
    """→ (what it said, whether it wrote a song; None where it failed; a word on why where it is
    none of ours)"""
    path, out, args = job
    said, wrote = io.StringIO(), None
    with contextlib.redirect_stdout(said):
        try:
            if 'm2t' not in _M2T:
                _M2T['m2t'] = load_midi2taud()
            wrote = convert(path, out, args, _M2T['m2t'])
        except Unsupported as e:
            wrote = str(e)
        except SystemExit as e:
            print(f'  {os.path.basename(path)}: {e}')
        except Exception as e:                       # noqa: BLE001 — said, and on to the next song
            print(f'  {os.path.basename(path)}: {type(e).__name__}: {e}')
    return said.getvalue(), wrote


def convert_all(jobs, args):
    wrote = silent = failed = 0
    other = {}
    with ProcessPoolExecutor(max(1, min(args.jobs, len(jobs) or 1))) as ex:
        for said, ok in ex.map(one_of_many, jobs):
            print(said, end='', flush=True)
            wrote += ok is True
            silent += ok is False
            failed += ok is None
            if isinstance(ok, str):
                other[ok] = other.get(ok, 0) + 1
    print(f'{wrote} converted' + (f', {silent} silent and left out' if silent else '')
          + (f', {failed} FAILED' if failed else ''))
    for why, n in other.items():
        print(f'{n} not converted: {why}')
    return failed or bool(other)


def file_name(path):
    """song.spc → `song Its Title.taud`"""
    try:
        with open(path, 'rb') as f:
            title = spclog.tags(f.read())['title']
    except (OSError, struct.error):
        title = ''
    title = ''.join('_' if c in '/\\' else c for c in title if c.isprintable())
    return f'{os.path.splitext(os.path.basename(path))[0]} {title}'.strip() + '.taud'


def convert_folder(folder, out_dir, args):
    os.makedirs(out_dir, exist_ok=True)
    files = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith('.spc')]
    return convert_all([(f, os.path.join(out_dir, file_name(f)), args) for f in files], args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input')
    ap.add_argument('output', nargs='?')
    ap.add_argument('--list', action='store_true', help='only say what it plays, and with what')
    ap.add_argument('--seconds', type=float, help='run the driver this long (default: by the file’s own tag)')
    ap.add_argument('--no-echo', dest='echo', action='store_false')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2), help='songs converted at a time, of a folder')
    ap.add_argument('--solo-voice', type=int, help=argparse.SUPPRESS)
    ap.add_argument('-v', '--verbose', action='store_true')
    argv, rest = sys.argv[1:], []
    if '--' in argv:                                         # everything after -- goes to midi2taud
        i = argv.index('--')
        argv, rest = argv[:i], argv[i + 1:]
    args = ap.parse_args(argv)
    args.rest = rest
    if os.path.isdir(args.input):
        sys.exit(1 if convert_folder(args.input, args.output or args.input, args) else 0)
    if args.input.lower().endswith('.rsn'):                  # a .rar of .spc files
        with tempfile.TemporaryDirectory() as tmp:
            try:
                r = subprocess.run(['7z', 'e', '-y', '-o' + tmp, '--', os.path.abspath(args.input)], capture_output=True, text=True)
            except FileNotFoundError:
                sys.exit('error: an .rsn is a .rar: 7z is needed to open it')
            if r.returncode:
                sys.exit(f'error: 7z cannot open {args.input}')
            sys.exit(1 if convert_folder(tmp, args.output or os.path.splitext(args.input)[0], args) else 0)
    try:
        convert(args.input, args.output or os.path.splitext(args.input)[0] + '.taud', args)
    except (Unsupported, OSError) as e:
        sys.exit(f'error: {e}')


if __name__ == '__main__':
    main()
