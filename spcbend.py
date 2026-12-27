"""spcbend.py — a voice's pitch as it moves, written as Taud's effects.

midi2taud gives a bend one portamento a row, from the row after the strike to the one before the end:
right for a wheel, but a game's sweeps are over in a row or two. Here the pitch of each held note is a
line with a corner at each row, laid through the curve the driver wrote (least squares), and each row
says its piece with what the engine has for it (Engine Spec §6.2, §8.8; Note Effects E, F, G, H):

  * a row the note is held over: a fine slide, E/F $Fxxx, which is heard evenly across all of the row
    (one wider than an octave: a coarse one);
  * the row that strikes it: a coarse slide, E/F $xxxx, which starts on the tick after the strike;
  * a pitch that jumps (legato): G $FFFF, on the jump's own tick (S $Dx in the other slot). One that falls
    on a row's first tick is there a tick late, as no slide moves on that one;
  * the row it is let go in: the same fine slide, the key-off's tick in ^ $dd00, which does not hold the row up;
  * a vibrato too quick for that: H, at the speed, depth and phase of the driver's, the line under it.

plan() is all that for a note; place() writes the cells; error() says how far off a choice of rows would be.
Pitches are note words with their fraction (4096 to the octave, C4 = $5000), times are Taud ticks.
"""

import math

SEMI = 4096 / 12.0
CENT = SEMI / 100
LOW, HIGH = 0x20, 0xFFFF
JUMP = 0.5 * SEMI             # a step this wide that is no part of a sweep is a jump
FINE = 0xFFF                  # the widest fine slide
STEP = 3 * CENT               # a move under three cents waits for the next row
STILL, STRIKE, FINE_ROW, LEAP = range(4)
CYCLE = 1088                  # H's phase steps to a cycle
DEPTH = 127 / 64              # what H swings to each side for each of its depth


def word(key):
    """A MIDI key with its fraction → a note word, inside what a cell can say."""
    return max(LOW, min(HIGH, 0x5000 + (key - 60) * SEMI))


# ── what the driver does ─────────────────────────────────────────────────────
def leaps(curve, tick):
    """Where the pitch jumps: [time]. A sweep is steps too (the driver moves the pitch once a round, by a
    semitone and more), but it goes on: the other steps the same way within a sequence tick go nearly as far."""
    steps = [(b[0], b[1] - a[1]) for a, b in zip(curve, curve[1:])]
    out = []
    for i, (x, d) in enumerate(steps):
        if abs(d) < JUMP:
            continue
        near = 0.0
        for way in (-1, 1):
            j = i + way
            while 0 <= j < len(steps) and abs(steps[j][0] - x) < 1.2 * tick:
                near += max(0.0, steps[j][1] * d / abs(d))
                j += way
        if near < 0.4 * abs(d):
            out.append(x)
    return out


def swings(curve, end):
    """The stretches of vibrato: [[[(time, which way)…]…]], the crests and troughs of each, three at least that
    come about as evenly and swing about as wide as the ones before. One that starts over (N-SPC's, with
    every note of a tie) goes on in the same stretch."""
    turns = []                                               # (time, pitch), crest and trough in turn
    way, best = 0, 0                                         # best: the furthest entry since the last turn
    for i in range(1, len(curve)):
        p = curve[i][1]
        if way == 0:
            if abs(p - curve[0][1]) > 4 * CENT:
                way, best = (1 if p > curve[0][1] else -1), i
        elif (p - curve[best][1]) * way > 0:
            best = i
        elif (curve[best][1] - p) * way > 4 * CENT:
            until = curve[best + 1][0]
            turns.append(((curve[best][0] + until) / 2, curve[best][1], way))
            way, best = -way, i
    out, i = [], 0
    while i + 2 < len(turns):
        j, wide = i + 1, abs(turns[i + 1][1] - turns[i][1])
        while j + 1 < len(turns):
            g, w = turns[j + 1][0] - turns[j][0], abs(turns[j + 1][1] - turns[j][1])
            mean = (turns[j][0] - turns[i][0]) / (j - i)
            if not (0.6 * mean < g < 1.6 * mean and 0.4 * wide < w < 2.5 * wide):
                break
            wide = w
            j += 1
        if j - i >= 2:
            run = [(x, way) for x, _p, way in turns[i:j + 1]]
            half = lambda r: (r[-1][0] - r[0][0]) / (len(r) - 1)
            if out and run[0][0] - out[-1][-1][-1][0] < 2.5 * half(run) and 0.8 < half(run) / half(out[-1][0]) < 1.25:
                out[-1].append(run)
            else:
                out.append([run])
        i = max(j, i + 1)
    return out


# ── what Taud can do ─────────────────────────────────────────────────────────
def rows_of(start, end, speed, jumps, shut=()):
    """The rows a note is held over and how its pitch can move in each: [(row, kind, tick, when)]; tick: the
    one it is struck on, or that a jump falls on; when: where the driver had that jump. shut: rows with
    no room for it."""
    first, last = start // speed, max(start, end - 1) // speed
    at = {}
    for x in jumps:
        q = max(start, round(x))
        if q // speed > first:                               # (a strike's own row cannot jump: it slides)
            at[q // speed] = max(1, q % speed), x
    out = [(first, STILL if first in shut else STRIKE, start % speed, None)]
    for r in range(first + 1, last + 1):
        out.append((r, STILL if r in shut else LEAP if r in at else FINE_ROW, *at.get(r, (0, None))))
    return out


def part(kind, tick, speed, t):
    """How much of its row's move a pitch has made, t ticks into the row."""
    if kind == FINE_ROW:
        return t / speed
    if kind == LEAP:
        return 1.0 if t >= tick else 0.0
    if kind == STRIKE and tick < speed - 1:
        return max(0.0, (t - tick - 1) / (speed - 1 - tick))
    return 0.0


def heard(curve, start, end):
    """The pitch twice a tick, a quarter in from either end."""
    out, k = [], 0
    for j in range(2 * (end - start)):
        t = start + (j + 0.5) / 2
        while k + 1 < len(curve) and curve[k + 1][0] <= t:
            k += 1
        out.append(curve[k][1])
    return out


def fit(want, start, speed, rows, firm=()):
    """The line through `want` (heard()'s): → ([the pitch it is struck at, and the pitch at each row's end],
    [how far off it is, for each of them]). firm: rows a vibrato is on, where the line must not chase
    what is left of it."""
    m = len(rows)
    a, b, c = [1e-9] * (m + 1), [0.0] * (m + 1), [0.0] * (m + 1)       # diagonal, right side, beside the diagonal
    for i, (r, kind, tick, _when) in enumerate(rows):
        stiff = 1e6 if kind == STILL or (kind == STRIKE and tick >= speed - 1) else speed if r in firm else 2e-3
        a[i] += stiff
        a[i + 1] += stiff
        c[i] -= stiff
    seen, first = [], rows[0][0]
    for j, p in enumerate(want):
        t = start + (j + 0.5) / 2
        i = min(m - 1, int(t // speed) - first)
        r, kind, tick, when = rows[i]
        w = part(kind, tick, speed, t - r * speed)
        seen.append((i, w))
        if when is not None and (t < when) != (w == 0.0):
            continue                                         # (between a jump and the tick it can fall on)
        u = 1 - w
        a[i] += u * u
        a[i + 1] += w * w
        c[i] += u * w
        b[i] += u * p
        b[i + 1] += w * p
    for i in range(m):                                       # (tridiagonal: down, and up again)
        f = c[i] / a[i]
        a[i + 1] -= f * c[i]
        b[i + 1] -= f * b[i]
    p = [0.0] * (m + 1)
    p[m] = b[m] / a[m]
    for i in range(m - 1, -1, -1):
        p[i] = (b[i] - c[i] * p[i + 1]) / a[i]
    p = [max(LOW, min(HIGH, x)) for x in p]
    return p, [abs(p[i] * (1 - w) + p[i + 1] * w - q) for (i, w), q in zip(seen, want)]


def wobble(runs, want, start, speed, rows, pos, taken):
    """One stretch of vibrato as H: → ({row: (tick it starts on, speed, depth)}, [its swing, for each of
    `want`], the oscillator's phase after it), or None where H cannot. pos: its phase before. A
    new note starts it at 0, and it stands still on rows without an H. taken: rows that have one."""
    half = sum(r[-1][0] - r[0][0] for r in runs) / sum(len(r) - 1 for r in runs)
    if CYCLE / (2 * half) > 255:                             # (under 4.3 ticks a cycle)
        return None

    def phase(t):
        """The driver's, in cycles: a sine's, on its crest at ¼."""
        run = next((r for r in reversed(runs) if r[0][0] - half / 2 <= t), runs[0])
        n = len(run)
        i = max(0, min(n - 2, next((i for i in range(n) if run[i][0] > t), n) - 1))
        a, b = run[i][0], run[i + 1][0]
        if t < a or t > b:                                   # outside: on as evenly as it goes on the mean
            i, a, b = (0, run[0][0], run[0][0] + half) if t < a else (n - 1, run[-1][0], run[-1][0] + half)
        return (0.25 if run[0][1] > 0 else 0.75) + (i + (t - a) / (b - a)) / 2

    def out_by(t, at):
        d = (at / CYCLE - phase(t)) % 1.0
        return d - 1 if d > 0.5 else d
    first, last = rows[0][0], rows[-1][0]
    free = {r for r, kind, _q, _w in rows if kind in (FINE_ROW, STRIKE)} - set(taken)
    begin, stop = max(start, runs[0][0][0] - half / 2), runs[-1][-1][0] + half / 2
    at = None                                                # the tick where the two agree best, soon
    for t in range(math.ceil(begin - 0.5), math.ceil(begin + 2.5 * half) + 1):
        r, q = t // speed, t % speed
        if t < start or r not in free or (r == first and t != start):
            continue
        cost = abs(out_by(t, pos)) + 0.05 * (t - begin) / half + (0.03 if q and r > first else 0.0)
        if at is None or cost < at[0]:
            at = cost, t
    if at is None:
        return None
    at = at[1]
    base = max(1, min(255, round(CYCLE / (2 * half))))
    cells, wave = {}, [0.0] * len(want)
    for r in range(at // speed, last + 1):
        if r not in free or (r + 0.5) * speed > stop:
            continue
        t0 = max(at, r * speed)
        by = out_by(t0, pos)
        fast = base
        if abs(by) > 0.06:                                   # it has drifted: a little faster or slower
            fast = round(base - max(-0.15 * base, min(0.15 * base, by * CYCLE / (speed - t0 % speed))))
            fast = max(1, min(255, fast))
        cells[r] = [t0 % speed, fast, 0]
        for j in range(max(0, 2 * (t0 - start)), min(len(want), 2 * ((r + 1) * speed - start))):
            wave[j] = math.sin(2 * math.pi * (pos + ((j + 0.5) / 2 + start - t0) * fast) / CYCLE)
        pos = (pos + fast * ((r + 1) * speed - t0)) % CYCLE
    if not cells:
        return None
    # its depth: how much of the wave there is in a cycle of the pitch, around each row
    span = max(1, round(2 * half))                           # (samples to half a cycle)
    total = [0.0]
    for p in want:
        total.append(total[-1] + p)

    def flat(j):
        lo, hi = max(0, j - span), min(len(want), j + span)
        return (total[hi] - total[lo]) / (hi - lo)
    left = {j: want[j] - flat(j) for j in range(len(want)) if wave[j]}
    held, swing = 0, [0.0] * len(want)
    for r, cell in cells.items():
        mid = (r + 0.5) * speed
        reach = max(half, speed / 2)
        near = [j for j in range(max(0, int(2 * (mid - reach - start))), min(len(want), int(2 * (mid + reach - start)) + 1)) if wave[j]]
        power = sum(wave[j] ** 2 for j in near)
        d = sum(wave[j] * left[j] for j in near) / power / DEPTH if power else 0
        d = max(1, min(255, round(d)))
        if abs(d - held) > max(1, 0.12 * held):
            held = d
        cell[2] = held
        for j in range(max(0, 2 * (r * speed - start)), min(len(want), 2 * ((r + 1) * speed - start))):
            swing[j] = wave[j] * held * DEPTH
    return cells, swing, pos


def plan(curve, start, end, speed, tick, shut=()):
    """A note's pitch in rows of `speed` ticks: → (rows_of()'s, fit()'s line, {row: (tick, speed, depth) of an H},
    how far off it all is for each half tick)."""
    want = heard(curve, start, end)
    rows = rows_of(start, end, speed, leaps(curve, tick), shut)
    line, off = fit(want, start, speed, rows)
    if sum(off) < 3 * CENT * len(off):
        return rows, line, {}, off
    cells, waves, pos = {}, [0.0] * len(want), 0
    for runs in swings(curve, end):
        got = wobble(runs, want, start, speed, rows, pos, cells)
        if got is None:
            continue
        cells.update(got[0])
        waves = [a or b for a, b in zip(waves, got[1])]
        pos = got[2]
    if cells:
        # the row it starts in the middle of, and the one that strikes the note, have no room for a slide too
        kinds = [(r, STILL if r in cells and (cells[r][0] or kind == STRIKE) else kind, q, when) for r, kind, q, when in rows]
        line2, off2 = fit([p - w for p, w in zip(want, waves)], start, speed, kinds, cells)
        if sum(off2) < 0.8 * sum(off):
            return kinds, line2, cells, off2
    return rows, line, {}, off


def error(curve, start, end, speed, tick):
    """How far the plan would be from the curve with rows of `speed` ticks: cents, summed over its ticks."""
    return sum(plan(curve, start, end, speed, tick)[3]) / CENT / 2


# ── the cells ────────────────────────────────────────────────────────────────
E, F, G, H, S, CARET = 0x0E, 0x0F, 0x10, 0x11, 0x1C, 0xDE
OFF = 1                                                      # the note column's key-off


def slide(by, steps):
    """A slide by `by`: a fine one, or in `steps` steps. → (the effect, how far it really goes)"""
    way = F if by > 0 else E
    if steps is None:
        n = round(abs(by))
        return (way, 0xF000 | n), math.copysign(n, by)
    n = min(0xEFFF, round(abs(by) / steps)) if steps > 0 else 0
    return (way, n), math.copysign(n * steps, by)


def place(m, cells, notes, song, speed, shift, curves, tick):
    """midi2taud's pass 3 (m: the module). curves: {(channel, its strike): (curve, where it ends)}, in ticks
    before the song was shifted. → how many cells it wrote. What moves the pitch is in the second slot where
    it can be: the first is where midi2taud puts levels and the tempo, but a G is heard in the first only."""
    wrote = 0
    slides = {}                                              # {row: [cell]} that a loop's jump may take back
    after = None if song.loop_start_ft is None else (song.loop_start_ft - shift) // speed
    for n in notes:
        got = curves.get((n.ch, n.start_ft + shift))
        if got is None:
            continue
        curve, end = [(x - shift, p) for x, p in got[0]], max(n.end_ft, got[1] - shift)
        first = n.start_ft // speed
        struck = cells[n.voice, first]
        if len(curve) == 1:
            struck['note'] = m.note_pitch(curve[0][1])
            continue
        lets = n.end_ft // speed                             # the row it is let go in: a fade may go on after
        shut = set()
        for r in range(first + 1, (end - 1) // speed + 1):
            c = cells.get((n.voice, r))
            if c is not None and not (c['note'] == OFF and r == lets):
                shut.add(r)                                  # the lane's next note begins in it: the end of this one
                end = min(end, (r + 1) * speed)
                break
        rows, line, wob, off_by = plan(curve, n.start_ft, end, speed, tick, shut)
        if struck['eff2'] is not None and rows[0][1] == STRIKE:
            # one slot left, and the note's level may want it: a wide bend goes before that, no other
            st, at = song.channels[n.ch], n.start_ft + shift
            if m._curve_at(st.cc11_ft, st.cc11_val, at, 127) != m._curve_at(st.cc11_ft, st.cc11_val, at - 1, 127):
                still = plan(curve, n.start_ft, end, speed, tick, shut | {first})
                if sum(still[3]) < sum(off_by) + 15 * CENT * len(off_by):
                    rows, line, wob, off_by = still
        now = struck['note'] = m.note_pitch(line[0])
        for (r, kind, q, _when), to in zip(rows, line[1:]):
            by, vib = to - now, wob.get(r)
            moves = kind != STILL and abs(by) >= STEP * (3 if vib else 1)
            if not moves and not vib:
                continue
            if vib:
                vib, at = (H, vib[1] << 8 | vib[2]), vib[0]
            c = struck if r == first else m._cell(cells, n.voice, r)
            wrote += 1
            if r > first:
                slides.setdefault(r, []).append(c)
            if r == first:
                what = vib
                if not vib:
                    what, gone = slide(by, speed - 1 - q)
                    if not what[1]:
                        continue
                    now += gone
                if struck['eff2'] is None:
                    struck['eff2'] = what
                else:
                    struck['eff'], struck['prio'] = what, m.PRIO_DELAY       # (the tempo may not take its place)
                continue
            off = c['note'] == OFF                           # let go in this row
            if off and c['eff2']:
                c['eff'], c['prio'] = (CARET, (c['eff2'][1] >> 8 & 15) << 8), m.PRIO_DELAY
                c['eff2'] = None
            if off and vib:
                c['eff2'] = vib
                continue
            # held into the loop, the pitch it comes round with is another: say where it goes, not how far
            if (kind == LEAP or (after is not None and first < after == r and not vib)) and not off:
                now = c['note'] = m.note_pitch(to)
                c['eff'] = (G, 0xFFFF if kind == LEAP else max(1, math.ceil(abs(by) / max(1, speed - 1))))
                c['prio'] = m.PRIO_DELAY
                if kind == LEAP and q > 1:
                    c['eff2'] = (S, 0xD000 | (q - 1) << 8)
                continue
            if vib and at:                                   # it starts in the middle of the row
                c['eff'], c['eff2'], c['prio'] = vib, (S, 0xD000 | at << 8), m.PRIO_DELAY
                continue
            if vib and moves:
                c['eff'], c['prio'] = vib, m.PRIO_DELAY
            if moves:
                c['eff2'], gone = slide(by, None if abs(by) <= FINE else speed - 1)
                now += gone
            else:
                c['eff2'] = vib
    if after is not None and song.loop_end_ft is not None:   # the jump back wants two slots on its row
        row = (song.loop_end_ft - shift) // speed - 1
        lanes = {n.voice for n in notes}
        room = lambda: sum(2 if c is None else (c['eff'] is None) + (c['eff2'] is None) for c in (cells.get((v, row)) for v in lanes))
        for c in slides.get(row, ()):
            if room() < min(3, 2 * len(lanes)) and c['eff2'] and c['eff2'][0] in (E, F, H):
                c['eff2'] = None
    return wrote
