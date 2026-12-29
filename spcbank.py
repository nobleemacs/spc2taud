"""spcbank.py — the S-DSP's sounds as a SoundFont: BRR samples, noise, ADSR and GAIN.

The formulas are Anomie's (tsvm reference_materials/snes_dsp/apudsp_jwdonal.txt).
"""

import cmath
import math
import struct

from drvenv import Env, MARK

RATE = 32000
FRAME = 64                          # samples an Env's frame: 2 ms
FRAME_SEC = FRAME / RATE
RATES = [0, 2048, 1536, 1280, 1024, 768, 640, 512, 384, 320, 256, 192, 160, 128, 96, 80, 64, 48, 40, 32,
         24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2, 1]
FULL = 0x7FF


class Sample:
    """pcm: 16-bit frames at 32 kHz for a pitch register of $1000. loop: (start, end) or None."""
    __slots__ = ('name', 'pcm', 'loop')

    def __init__(self, name, pcm, loop):
        self.name, self.pcm, self.loop = name, pcm, loop


# ── BRR ──────────────────────────────────────────────────────────────────────
def clamp16(x):
    return max(-32768, min(32767, x))


def block(ram, at, p1, p2):
    """Nine bytes → (sixteen frames, the last two). p1, p2: the two before, as the DSP keeps them."""
    head = ram[at]
    shift, kind = head >> 4, head >> 2 & 3
    out = []
    for i in range(16):
        b = ram[(at + 1 + (i >> 1)) & 0xffff]
        s = (b >> 4) if i % 2 == 0 else b & 15
        s = s - 16 if s > 7 else s
        s = (s << shift) >> 1 if shift <= 12 else (-2048 if s < 0 else 0)
        h = p2 >> 1
        if kind == 1:
            s += (p1 >> 1) + (-p1 >> 5)
        elif kind == 2:
            s += p1 - h + (h >> 4) + (p1 * -3 >> 6)
        elif kind == 3:
            s += p1 - h + (p1 * -13 >> 7) + (h * 3 >> 4)
        s = clamp16(s) * 2
        s = (s + 32768) % 65536 - 32768                      # (it wraps: 15 bits)
        out.append(s)
        p1, p2 = s, p1
    return out, p1, p2


def decode(ram, start, again):
    """→ (frames, loop). A loop's first pass may start from other frames than the later ones do
    (the filters look two back): then the second is written out and looped instead."""
    pcm, p1, p2 = [], 0, 0

    def go(at):
        nonlocal p1, p2
        for _ in range(4000):
            got, p1, p2 = block(ram, at, p1, p2)
            pcm.extend(got)
            head = ram[at]
            at = (at + 9) & 0xffff
            if head & 1:
                return head & 2, True
        return 0, False
    looped, ended = go(start)
    if not looped or not ended:
        return pcm, None
    whole = len(pcm)
    inside = (again - start) // 9 * 16 if (again - start) % 9 == 0 and 0 <= again - start < whole // 16 * 9 else None
    last = pcm[inside:] if inside is not None else None
    at = whole
    for _ in range(4):                                       # until a pass is the same as the one before
        go(again)
        now = pcm[at:]
        if last is not None and len(now) == len(last) and max(abs(a - b) for a, b in zip(now, last)) <= 256:
            pcm[at:] = []
            return pcm, (at - len(now), at)
        last, at = now, len(pcm)
    return pcm, (at - len(last), at)


def full(pcm):
    """→ (the sample as loud as it goes, what that turned it up by): Taud's have eight bits, and
    many a BRR sample uses a tenth of its sixteen.

    As loud as it goes is bytes 1…254, never 0 or 255: three frames in a row at either are full scale to
    the Gaussian, whose sum then runs over and comes out upside down (at phases 0, 1 and 9 of 256). The
    chip does that too, but only with a sample that is that loud by itself, and this gain is ours."""
    top = max(max(pcm), -min(pcm), 1)
    up = min(32.0, 32511.0 / top)
    return [round(v * up) for v in pcm], up


def noise(rate):
    """The DSP's noise at one of its 32 rates: a 15-bit shift register, a whole round of it, or
    two seconds where the rate is slow."""
    n, out, hold = 0x4000, [], RATES[rate]
    if not hold:
        return [0] * 32
    count = min(32767, max(4096, 2 * RATE // hold)) if hold > 1 else 32767
    for _ in range(count):
        n = ((n << 13 ^ n << 14) & 0x4000) ^ n >> 1
        v = (n * 2 + 32768) % 65536 - 32768
        out.extend([v] * hold)
        if len(out) >= 65000:
            break
    return out[:65000]


# ── what key a sample sounds ─────────────────────────────────────────────────
C4 = 0x85F / 4.0              # N-SPC's note table: what C4 puts in the pitch register at a tuning of 1


def tunings(ram, pairs):
    """An N-SPC driver's own word on how high its samples are: → {(number, ADSR 1, ADSR 2): the key
    a pitch register of $1000 sounds}. Its instrument table has six bytes each: number, ADSR 1, ADSR 2,
    GAIN, and the tuning, 8.8, high byte first (Super Mario World's: five, a whole tuning). Where
    the table lies is each game's own, so it is found by the instruments heard, `pairs`: they all
    stand in it. Konami's has the same six."""
    if len(pairs) < 2:
        return {}
    where = {p: [i for i in range(0x200, 0xFFC0) if ram[i] == p[0] and ram[i + 1] == p[1] and ram[i + 2] == p[2]]
             for p in pairs}
    best = {}
    size = 6
    for step in (6, 5):
        for p in pairs:
            for i in where[p]:
                hits = {q: j for q in pairs for j in where[q] if abs(j - i) < step * 64 and (j - i) % step == 0}
                if len(hits) > len(best):
                    best, size = hits, step
    if len(best) < 2:
        return {}
    out = {}
    for p, i in best.items():
        tuning = ram[i + 4] + ram[i + 5] / 256.0 if size == 6 else ram[i + 4]
        if 0.2 < tuning < 64:
            out[p] = 60 + 12 * math.log2(4096 / (C4 * tuning))
    return out


def pitch_of(pcm, loop, sure=0.98):
    """The key (and fraction) the sample sounds at 32 kHz, or None. A loop is periodic to the
    letter, so its spectrum is lines, and its likeness to itself a part of it on is a sum over them: the
    smallest part it repeats in is a period. A loop too long for that, and a sample without one,
    goes by its autocorrelation."""
    if loop and 8 <= loop[1] - loop[0] <= 1024:
        x = pcm[loop[0]:loop[1]]
        n = len(x)
        power = [0.0] + [abs(sum(x[i] * cmath.exp(-2j * math.pi * k * i / n) for i in range(n))) ** 2
                         for k in range(1, min(n // 2, 96) + 1)]
        total = sum(power)
        if total <= 0:
            return None
        for parts in range(min(n // 8, 48), 0, -1):
            if sum(p * math.cos(2 * math.pi * k / parts) for k, p in enumerate(power)) >= sure * total:
                return key_of(RATE * parts / n)
    x = pcm[loop[0]:loop[1]] if loop and loop[1] - loop[0] > 512 else pcm[min(len(pcm) // 8, 1024):]
    x = x[:2048]
    n = len(x)
    if n < 400:
        return None
    mean = sum(x) / n
    x = [v - mean for v in x]
    w = n // 2
    e0 = sum(v * v for v in x[:w])
    if e0 <= 0:
        return None
    top = min(w, 800)
    cors = [0.0] * top
    for lag in range(8, top):
        y = x[lag:lag + w]
        cors[lag] = sum(a * b for a, b in zip(x, y)) / math.sqrt(e0 * sum(b * b for b in y) + 1)
    best = max(cors)
    if best < 0.85:
        return None
    lag = next((i for i in range(9, top - 1) if cors[i] > best * 0.94 and cors[i] >= cors[i - 1] and cors[i] >= cors[i + 1]), None)
    if lag is None:                                          # (it only rises or falls: no period in reach)
        return None
    a, b, c = cors[lag - 1:lag + 2]
    d = a - 2 * b + c
    return key_of(RATE / (lag + (0.5 * (a - c) / d if d else 0.0)))


def key_of(hz):
    return 69 + 12 * math.log2(hz / 440.0)


# ── envelopes ────────────────────────────────────────────────────────────────
def adsr(a1, a2, seconds=20.0):
    """What the two bytes do to a held note: ([level 0…1 a frame], the level it stays at)."""
    env, t, out = 0, 0, []
    limit = int(seconds * RATE)
    steps = [(0, 0)]
    rate = (a1 & 15) * 2 + 1
    by = 0x20 if rate < 31 else 0x400
    while env < FULL:
        t += RATES[rate]
        env = min(FULL, env + by)
        steps.append((t, env))
    down = lambda e: max(0, e - 1 - (e - 1 >> 8))
    to = a2 >> 5
    rate = (a1 >> 3 & 0x0e) + 0x10
    while env >> 8 != to and env > 0:
        t += RATES[rate]
        env = down(env)
        steps.append((t, env))
    rate = a2 & 31
    if rate:
        while env > 0 and t < limit:
            t += RATES[rate]
            env = down(env)
            steps.append((t, env))
    end = env if rate == 0 else 0
    i, n = 0, math.ceil((t + 1) / FRAME)
    for k in range(n):                                       # what stands in the middle of each frame
        while i + 1 < len(steps) and steps[i + 1][0] <= (k + 0.5) * FRAME:
            i += 1
        out.append(steps[i][1] / FULL)
    return out, end / FULL


def let_go(level):
    """KOFF: 8 of $7FF each sample, 8 ms from the top."""
    out, v = [], level * FULL
    while v > 0:
        out.append(max(0.0, v - 8 * FRAME / 2) / FULL)
        v -= 8 * FRAME
    return out


def make_env(held, sustain, release=None):
    return Env(held, sustain, let_go(sustain) if release is None else [v * sustain for v in release], FRAME_SEC)


# ── the SoundFont ────────────────────────────────────────────────────────────
def _name20(s):
    return s.encode('ascii', 'replace')[:20].ljust(20, b'\0')


def _tc(sec):
    return max(-12000, min(8000, round(1200 * math.log2(max(sec, 0.001)))))


def sf2_env(held, sustain, release=None):
    """SF2's own four numbers, for the .sf2 that is kept: the attack by when it passes half,
    the decay by its fall."""
    if not held or max(held) <= 0:
        return [(37, 0 if sustain > 0 else 1000)]
    top = max(held)
    peak = next(i for i, v in enumerate(held) if v >= top * 0.98)
    half = next(i for i, v in enumerate(held) if v >= top * 0.5)
    tail = held[peak:]
    gens = [(34, _tc(2 * half * FRAME_SEC))]
    floor = max(sustain, 10 ** (-60 / 20))
    down = next((i for i, v in enumerate(tail) if v <= floor * 1.05), len(tail))
    fall = 20 * math.log10(max(1e-3, tail[min(down, len(tail) - 1)] / top)) if tail else 0.0
    if fall < -1:
        gens.append((36, _tc(down * FRAME_SEC * 100.0 / -fall)))
        gens.append((37, 1000 if sustain <= 1e-3 else min(1000, round(-200 * math.log10(sustain / top)))))
    gens.append((38, _tc(0.03 if release is None else max(0.03, len(release) * FRAME_SEC))))
    return gens


class Preset:
    """name, bank, prog, sample (its index), root + semis + cents (what the register $1000 sounds as; the semis
    where a root is past the keyboard's end: some games tune a sample there),
    env (held, sustain, release or None for the chip's own)"""

    def __init__(self, **k):
        self.__dict__.update(k)


def build_sf2(path, presets, samples, title, comment, envs=None):
    """With `envs` (a dict to fill) the file is for midi2taud alone: every zone names its
    drvenv.Env in it by generator 59, and names may be longer than SF2's 20 characters."""
    smpl, shdr = bytearray(), bytearray()
    for s in samples:
        start = len(smpl) // 2
        smpl += struct.pack(f'<{len(s.pcm)}h', *s.pcm) + bytes(92)
        end = start + len(s.pcm)
        ls, le = (start + s.loop[0], start + s.loop[1]) if s.loop else (start, end)
        shdr += _name20(s.name) + struct.pack('<IIIIIBbHH', start, end, ls, le, RATE, 60, 0, 0, 1)
    shdr += _name20('EOS') + bytes(26)

    phdr, pbag, pgen = bytearray(), bytearray(), bytearray()
    inst, ibag, igen = bytearray(), bytearray(), bytearray()
    for i, p in enumerate(presets):
        phdr += _name20(p.name) + struct.pack('<HHHIII', p.prog, p.bank, i, 0, 0, 0)
        pbag += struct.pack('<HH', len(pgen) // 4, 0)
        pgen += struct.pack('<HH', 41, i)
        gens = [(43, 127 << 8)]
        if envs is None:
            gens += sf2_env(*p.env)
        gens += [(54, 1 if samples[p.sample].loop else 0), (51, p.semis), (52, p.cents)]
        if envs is not None:
            envs[len(envs) + 1] = make_env(*p.env)
            gens.append((MARK, len(envs)))
        gens += [(58, p.root), (53, p.sample)]
        inst += _name20(p.name) + struct.pack('<H', len(ibag) // 4)
        ibag += struct.pack('<HH', len(igen) // 4, 0)
        for op, amount in gens:
            igen += struct.pack('<HH' if op in (43, MARK, 53, 54, 58) else '<Hh', op, amount)
    phdr += _name20('EOP') + struct.pack('<HHHIII', 0, 0, len(presets), 0, 0, 0)
    pbag += struct.pack('<HH', len(pgen) // 4, 0)
    pgen += bytes(4)
    inst += _name20('EOI') + struct.pack('<H', len(ibag) // 4)
    ibag += struct.pack('<HH', len(igen) // 4, 0)
    igen += bytes(4)

    def chunk(cid, data):
        data = bytes(data)
        return cid + struct.pack('<I', len(data)) + data + (b'\0' if len(data) & 1 else b'')

    def lst(kind, parts):
        return chunk(b'LIST', kind + b''.join(parts))

    def zstr(s):
        return s[:250].encode('latin-1', 'replace') + b'\0'
    info = [chunk(b'ifil', struct.pack('<HH', 2, 1)), chunk(b'isng', b'EMU8000\0'),
            chunk(b'INAM', zstr(title or 'SPC')), chunk(b'ICMT', zstr(comment))]
    if envs is not None:                                     # (midi2taud reads the long names)
        info.append(chunk(b'mtpn', '\x1e'.join(p.name for p in presets).encode()))
    pbags = [chunk(b'phdr', phdr), chunk(b'pbag', pbag), chunk(b'pmod', bytes(10)), chunk(b'pgen', pgen),
             chunk(b'inst', inst), chunk(b'ibag', ibag), chunk(b'imod', bytes(10)), chunk(b'igen', igen), chunk(b'shdr', shdr)]
    with open(path, 'wb') as f:
        f.write(chunk(b'RIFF', b'sfbk' + lst(b'INFO', info) + lst(b'sdta', [chunk(b'smpl', smpl)]) + lst(b'pdta', pbags)))
