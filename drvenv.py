"""drvenv.py — a console driver's envelopes, releases and channel takeovers, for Taud.
The SAME FILE stands in 2sf2taud/, gsf2taud/ and spc2taud/: change all three.

midi2taud plays an SF2 release as the instrument's Volume Fadeout: a straight line
in amplitude, over a quarter of the release's time. A sound driver's release is
its own curve (the DS's and DirectSound's fall by so many dB a frame, a CGB
channel's by one of 16 steps), so a released note stayed too loud and then stopped
short: 5 dB up on Route 203's bass before it was gone. The parts:

draw()     the driver's own curve, a level a frame, as a Taud volume envelope of at
           most 25 nodes: attack and decay, the SUSTAIN node, and after it the
           release. The instrument's New Note Action is 4, Release: a key-off, or
           the note being displaced, puts the playhead on the sustain node, and the
           release plays from there (TAUD_ENGINE_SPEC.md §5.7, §7.5). No fadeout.

group()    That release starts at the sustain node's level, whatever level the note
           had reached. So the notes are sorted by the level they are let go at, zone
           by zone (cluster()): the sustain node of a zone stands where its notes are
           let go, and only where one zone needs a second level is there a second
           instrument, `P002 split -8dB` beside `P002 split`. A note never outlives
           its node by more than a cluster is wide.

heard()    The drivers have few channels: a new note takes a releasing one over, and
           the tail is gone where Taud's rings on. An instrument's release runs
           faster by the share of its energy those takeovers let through. Written
           into the cells instead (note cuts, S $7300, S $7000: hundreds a song) they
           moved no score by more than 0.02 dB, so they are not.

fit_sample() resamples a recording too long for a Taud record.

is_kit()   What is called `drums` is a drum kit: marked as percussion, its notes shown by
           General MIDI's drum names (the `INtn` section). Neither changes a sound.

install() puts all this into a loaded midi2taud, by wrapping its functions; the file on
disk is untouched. A zone names its envelope by generator 59 (unused5 in SF2.04
§8.1.2: read by nobody) in the SoundFont handed to midi2taud.
"""

import binascii
import math
import re
import struct

MARK = 59                     # the SF2 generator that names a zone's Env
NODES = 25
FULL = 255
NNA_RELEASE = 0x20            # byte 186: Nnn = 4 (bit 5 is its high bit, 0–1 its low ones)
NNA_BITS = 0x23
GM_DRUMS = 10128              # the notation that names a key by its General MIDI drum (TAUD_FILE_FORMAT.md §9.20)


def db(x):
    return 20.0 * math.log10(x) if x > 1e-9 else -180.0


def minifloat(i):
    e, m = i >> 5, i & 31
    return m / 256.0 if e == 0 else (32 + m) * 2.0 ** (e - 1) / 256.0


TIMES = [minifloat(i) for i in range(256)]


class Env:
    """One zone's curves, amplitudes 0…1 a driver frame: `held` from the note's first
    frame until it reaches `sustain` (where it stays), `release` from the frame of
    the key-off on, down to 0 (or its last level, if the driver stops there)."""
    __slots__ = ('held', 'sustain', 'release', 'frame', 'drawn', 'pitch', 'part')

    def __init__(self, held, sustain, release, frame):
        self.held, self.sustain, self.release, self.frame = held, sustain, release, frame
        self.drawn = {}
        self.pitch = None             # (semitones off the zone's own pitch, seconds a step), where it moves by itself
        self.part = None              # a word: the zones of another word are another layer of the instrument

    def nodes(self, tick):
        k = round(tick * 1e6)
        if k not in self.drawn:
            self.drawn[k] = draw(self.held, self.sustain, self.release, self.frame, tick)
        return self.drawn[k]


def draw_pitch(steps, dt, tick):
    """A pitch that moves by itself (a GBA square's sweep) as a Taud pitch envelope: eighths
    of a semitone about $80, a node a tick as long as there are nodes. The engine gives a
    tick one pitch, so it is the one of the tick's middle."""
    at = lambda t: steps[min(len(steps) - 1, int(max(0.0, t) / dt))]
    one = next(i for i, s in enumerate(TIMES) if s >= tick)
    left = len(steps) * dt
    k = one if left <= 23 * TIMES[one] else next(i for i, s in enumerate(TIMES) if s >= left / 23 or i == 255)
    nodes, t = [], 0.0
    for j in range(NODES):
        i = one if j < 12 else k                                 # fine while it moves most
        nodes.append((max(0, min(255, 128 + round(8.0 * at(t + tick / 2.0)))), i if j < NODES - 1 else 0))
        t += TIMES[i]
    return nodes


def _reader(levels, last, frame):
    """The curve at time t, level k standing in the middle of its frame."""
    n = len(levels)

    def at(t):
        x = t / frame - 0.5
        if x <= 0:
            return levels[0] if n else last
        i = int(x)
        if i >= n:
            return last
        a = levels[i]
        b = levels[i + 1] if i + 1 < n else last
        return a + (b - a) * (x - i)
    return at


def _fit(at, first, end_level, length, tick, tol):
    """Nodes [(value, minifloat index)…] whose straight lines follow at(t), from
    `first` at 0 to `end_level` once `length` is over (that last node left out).
    A step is never under a tick: the engine passes one node a tick at most."""
    nodes = []
    t, v = 0.0, first
    lo = next(i for i, s in enumerate(TIMES) if s >= tick)
    while t < length and len(nodes) <= NODES:
        best = None
        misses = 0
        for i in range(lo, 256):
            d = TIMES[i]
            t1 = t + d
            v1 = at(t1) if t1 < length else end_level
            worst = 0.0
            n = max(2, min(24, int(d / tick * 2)))
            for j in range(1, n):
                x = t + d * j / n
                want = at(x)
                err = abs(v + (v1 - v) * j / n - want) / (want * tol + 0.03 * tol + 0.0015)
                if err > worst:
                    worst = err
                    if worst > 1.0:
                        break
            if worst <= 1.0 or best is None:
                best = (i, t1, v1)
                misses = 0
                if t1 >= length:
                    break
            else:
                misses += 1
                if misses > 6:
                    break
        i, t, v1 = best
        nodes.append((v, i))
        v = v1
    return nodes


def draw(held, sustain, release, frame, tick):
    """→ ([(0…255, minifloat index)] × 25, the sustain node's index).

    The engine sets an envelope at the end of each tick and glides to it over the
    next: what it reads at t is heard at t + tick, so the held curve is read a tick
    on. The release is not: its key-off is written a tick early instead (let_go_early),
    which no curve, however steep, is too short for."""
    at_h = _reader(held, sustain, frame)
    at_r = _reader(release, 0.0, frame)
    len_h = max(0.0, len(held) * frame - tick) if held else 0.0
    # the release ends where it rounds to nothing
    n = next((i for i, v in enumerate(release) if v < 0.5 / FULL), len(release))
    len_r = max(tick, n * frame)
    first = at_h(tick / 2.0) if len_h else sustain
    tol = 0.03
    while True:
        a = _fit(lambda t: at_h(t + tick), first, sustain, len_h, tick, tol) if len_h else []
        r = _fit(at_r, sustain, 0.0, len_r, tick, tol) if sustain > 0 else []
        if len(a) + len(r) + 1 <= NODES:
            break
        tol *= 1.25
    q = lambda v: max(0, min(FULL, round(v * FULL)))
    nodes = [(q(v), i) for v, i in a + r]
    if not r:
        nodes.append((q(sustain), 0))         # silent already: nothing to release
    sus = len(a)
    nodes += [(0, 0)] * (NODES - len(nodes))
    return nodes, sus


# ── the level a note is let go at ────────────────────────────────────────────
def width(level_db):
    """How far the levels of one instrument may lie apart: 3 dB, more once quiet."""
    return 3.0 + max(0.0, -12.0 - level_db) * 0.25


class Group:
    """The notes that share an instrument: at(zone) = (the level its notes are let go
    at, whether that is in the attack)."""

    def __init__(self, zones, default, suffix):
        self.zones, self.default, self.suffix = zones, default, suffix

    def at(self, zone):
        return self.zones.get(zone, self.default)


def group(notes):
    """notes: [(zone, level 0…1, rising, needs a release)] of one instrument, zones by
    any name → (Groups, the most used first; a Group for each note)."""
    by = {}
    for i, n in enumerate(notes):
        by.setdefault(n[0], []).append(i)
    clusters = {}
    rank = [0] * len(notes)
    for zone, members in by.items():
        clusters[zone], index = cluster([notes[i][1:] for i in members])
        for i, g in zip(members, index):
            rank[i] = g
    groups = []
    for g in range(max(len(c) for c in clusters.values())):
        levels = sorted((notes[i][1], notes[i][2]) for i in range(len(notes)) if rank[i] == g)
        mid = levels[len(levels) // 2]
        zones = {z: c[g] if g < len(c) else c[0] for z, c in clusters.items()}
        groups.append(Group(zones, mid, '' if g == 0 else
                            (' rise ' if mid[1] else ' ') + level_name(mid[0])))
    names = {}
    for x in groups:                          # two at one rounded level: number them
        names[x.suffix] = names.get(x.suffix, 0) + 1
        if names[x.suffix] > 1:
            x.suffix += f' {names[x.suffix]}'
    return groups, [groups[g] for g in rank]


def cluster(notes):
    """notes: [(level 0…1, rising, needs a release)] → (groups, index per note).
    A group is (level, rising): `rising` is a note let go in its attack. A note
    whose release never sounds (it is cut) is content with any deeper group."""
    key = lambda n: max(-60.0, db(n[0]))
    # all but at the top of its attack is at the top of it
    notes = [(n[0], n[1] and key(n) < -1.5, n[2]) for n in notes]
    groups = []                              # [rising, top dB, bottom dB, members]
    for rising in (False, True):
        need = sorted((i for i, n in enumerate(notes) if n[1] == rising and n[2]),
                      key=lambda i: -key(notes[i]))
        mine = []
        for i in need:
            v = key(notes[i])
            if not mine or mine[-1][1] - v > width(mine[-1][1]):
                mine.append([rising, v, v, []])
            mine[-1][2] = v
            mine[-1][3].append(i)
        rest = [i for i, n in enumerate(notes) if n[1] == rising and not n[2]]
        for i in sorted(rest, key=lambda i: key(notes[i])):
            v = key(notes[i])
            ok = [g for g in mine if g[2] <= v + 1.5] if not rising else \
                 [g for g in mine if g[1] >= v - 1.5]
            if ok:
                (max if not rising else min)(ok, key=lambda g: g[2])[3].append(i)
            else:
                g = [rising, v, v, [i]]
                mine.append(g)
        groups += mine
    groups.sort(key=lambda g: -len(g[3]))
    index = [0] * len(notes)
    out = []
    for gi, (rising, _t, _b, members) in enumerate(groups):
        levels = sorted(notes[i][0] for i in members if notes[i][2])
        if levels:
            level = levels[len(levels) // 2]
        else:                                # none is let go: as far as any of them gets
            level = (max if rising else min)(notes[i][0] for i in members)
        out.append((level, rising))
        for i in members:
            index[i] = gi
    return out, index


def held_until(levels, sustain, level, rising):
    """The held curve as far as `level`: → (levels before it, the node's level)."""
    if rising:
        n = next((i for i, v in enumerate(levels) if v >= level), len(levels))
        return levels[:n], (level if n < len(levels) else sustain)
    level = max(level, sustain)
    top = max(range(len(levels)), key=lambda i: levels[i], default=0)
    n = next((i for i in range(top, len(levels)) if levels[i] <= level), len(levels))
    return levels[:n], level


def heard(fall, tails, frame):
    """The release as the driver's few channels let it be heard: `tails` are the
    seconds each of the instrument's notes had before another note took its channel
    (inf: it rang out). The curve is run through faster by the share of its energy
    that sounds, on the mean of them."""
    if not tails or not fall:
        return fall
    total = [0.0]
    for v in fall:
        total.append(total[-1] + v * v)
    if total[-1] <= 0.0:
        return fall
    share = sum(total[min(len(fall), max(0, round(min(t, 1e6) / frame)))] for t in tails) \
        / len(tails) / total[-1]
    share = max(share, 1.0 / len(fall), 0.05)
    n = max(1, math.ceil(len(fall) * share))
    return [fall[min(len(fall) - 1, int((k + 0.5) / share))] for k in range(n)]


def level_name(level):
    return f'{round(db(level))}dB' if level > 0.001 else 'silent'


# ── samples past the record's 65535 frames ───────────────────────────────────
FRAMES = 65535


def fit_sample(data, loop):
    """→ (data, loop, ratio): 16-bit frames resampled to fit a Taud record where they
    are too many (what follows a loop is never heard). midi2taud would keep the
    start, loop its end and fade that out: a jingle that is one recording 94 000
    frames long rang on instead of ending. A Kaiser-windowed sinc, 32 zero
    crossings, cut at the new rate's half."""
    if loop:
        data = data[:loop[1]]
    n = len(data)
    if n <= FRAMES:
        return data, loop, 1.0
    if loop:                                 # a loop of whole frames, or it is out of tune
        size = math.floor((loop[1] - loop[0]) * FRAMES / n)
        ratio = size / (loop[1] - loop[0])
        m = min(FRAMES, math.floor(n * ratio))
        loop = (m - size, m)
    else:
        m, ratio = FRAMES, FRAMES / n
    cut, half = ratio * 0.97, 16
    reach = math.ceil(half / cut)
    i0 = lambda x: sum((x * x / 4) ** k / math.factorial(k) ** 2 for k in range(20))
    steps = 256
    table = []
    for j in range(half * steps + 2):
        x = j / steps
        w = i0(8.0 * math.sqrt(max(0.0, 1.0 - (x / half) ** 2))) / i0(8.0)
        table.append((math.sin(math.pi * x) / (math.pi * x) if x else 1.0) * w * cut)
    out = []
    end = n - (m / ratio)                    # the last frame stays the last
    for k in range(m):
        pos = k / ratio + (end if loop else 0.0)
        a = max(0, math.ceil(pos - reach))
        acc = 0.0
        for i in range(a, min(n, int(pos + reach) + 1)):
            y = abs(i - pos) * cut * steps
            j = int(y)
            if j < half * steps:
                acc += data[i] * (table[j] + (table[j + 1] - table[j]) * (y - j))
        out.append(max(-32768, min(32767, round(acc))))
    return out, loop, ratio


def let_go_early(notes):
    """midi2taud's notes, each let go a tick sooner: where its release then is heard to
    begin is where the driver's does. Not one of a single tick, nor one another note of
    its channel begins at the end of: that note takes its lane, and lets it go."""
    struck = {(n.ch, n.start_ft) for n in notes}
    for n in notes:
        if n.end_ft - n.start_ft > 1 and (n.ch, n.end_ft) not in struck:
            n.end_ft -= 1


# ── drum kits ────────────────────────────────────────────────────────────────
def is_kit(name):
    """Whether an instrument's name says it is a drum kit: `P127 drums`, `drums DC45D4 PSG`."""
    return re.search(r'\bdrums\b', name, re.I) is not None


def drum_names(names):
    """The `INtn` section (TAUD_FILE_FORMAT.md §9.20) that has the kits among an instrument
    table's names shown as General MIDI's drums; b'' where there is none. (A layer, from $100 on, is
    shown nowhere.)"""
    out = b''.join(struct.pack('<4H', slot, 0, GM_DRUMS, binascii.crc_hqx(name.encode('utf-8', 'replace'), 0xFFFF))
                   for slot, name in enumerate(names[:0x100]) if name and is_kit(name))
    return b'INtn' + struct.pack('<I', len(out)) + out if out else b''


# ── midi2taud ────────────────────────────────────────────────────────────────
def install(m2t):
    """→ the {mark: Env} the wrapped midi2taud reads: fill it before main()."""
    for name in ('_zone_fadeout', '_effective_vol_env', '_instrument_records',
                 'ENV_PRESENT_BIT', 'ENV_SUS_ENABLE', 'INST_VOLENV8', 'allocate_voices', '_pitch_env_block',
                 '_partition_layers', 'allocate_slots', 'build_project_data', 'PERCUSSION_FLAG', 'META_PERCUSSION_FLAG'):
        if not hasattr(m2t, name):
            raise SystemExit(f'error: midi2taud.py changed: it has no {name}')
    envs = {}
    env_of = lambda z: envs.get(z.src['igen'].get(MARK)) if getattr(z, 'src', None) else None

    fade = m2t._zone_fadeout
    m2t._zone_fadeout = lambda z, *rest: fade(z, *rest) if env_of(z) is None else 0

    effective = m2t._effective_vol_env

    def effective_vol_env(z, ms, bpm0=None, *rest):
        # (never midi2taud's own fade for a sample too long: fit_sample)
        env = env_of(z)
        if env is None:
            return effective(z, ms, bpm0, *rest)
        nodes, sus = env.nodes(2.5 / bpm0 if bpm0 else 0.02)
        return {'loop': m2t.ENV_PRESENT_BIT, 'sustain': m2t.ENV_SUS_ENABLE | sus << 8 | sus,
                'nodes': list(nodes)}
    m2t._effective_vol_env = effective_vol_env

    pitch = m2t._pitch_env_block

    def pitch_env_block(z):
        env = env_of(z)
        if env is None or env.pitch is None:
            return pitch(z)
        return {'loop': m2t.ENV_PRESENT_BIT, 'sustain': 0,
                'nodes': draw_pitch(*env.pitch, envs.get('tick', 0.02))}
    m2t._pitch_env_block = pitch_env_block

    allocate = m2t.allocate_voices

    def allocate_voices(notes, *rest):
        let_go_early(notes)
        return allocate(notes, *rest)
    m2t.allocate_voices = allocate_voices

    records = m2t._instrument_records

    def instrument_records(sf, layer_insts, meta_records, *rest):
        out = records(sf, layer_insts, meta_records, *rest)
        for ti in layer_insts:
            if ti.usable and env_of(ti.canonical.zone) is not None:
                o = ti.slot * 256 + 186
                out[o] = (out[o] & ~NNA_BITS) | NNA_RELEASE
            if ti.usable and is_kit(ti.name):
                out[ti.slot * 256 + 14] |= m2t.PERCUSSION_FLAG
        for slot, name, _layers in meta_records:
            if is_kit(name):
                out[slot * 256] |= m2t.META_PERCUSSION_FLAG
        return out
    m2t._instrument_records = instrument_records

    partition = m2t._partition_layers
    part_of = lambda z: env_of(z).part if env_of(z) is not None else None

    def partition_layers(zones, *rest):
        parts = list(dict.fromkeys(part_of(z) for z in zones))
        if len(parts) < 2:
            return partition(zones, *rest)
        done = [partition([z for z in zones if part_of(z) == x], *rest) for x in parts]
        return sum((d[0] for d in done), []), sum(d[1] for d in done), sum(d[2] for d in done)
    m2t._partition_layers = partition_layers

    slots = m2t.allocate_slots

    def allocate_slots(*args):
        layer_insts, meta_records, slot_name, note_slot = slots(*args)
        for ti in layer_insts:
            if ti.is_meta_layer and part_of(ti.canonical.zone):
                slot_name[ti.slot] = f'{ti.name} {part_of(ti.canonical.zone)}'
        return layer_insts, meta_records, slot_name, note_slot
    m2t.allocate_slots = allocate_slots

    project = m2t.build_project_data

    def build_project_data(**what):
        out = project(**what)
        return out + drum_names(what.get('instrument_names') or []) if out else out
    m2t.build_project_data = build_project_data
    return envs
