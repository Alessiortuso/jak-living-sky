# Jak Living Sky: the merchant's last arena fight, the Klaww rematch, on Misty's arena. Writes the small extra level
# "klawwarena" (custom_assets/jak1/levels/klawwarena: jsonc, gd, a tiny glb far below so Jak is never inside it),
# loaded beside Misty for the fight as the PDS sentinel's pdsarena is: Misty stays the level Jak is in (its look, sky,
# sounds); this one only brings Klaww (the game's own art group, ogreboss-ag), the blue eco launcher's pad
# (arenalauncher: arenalauncher_model.py) and the fight's code (goal_src/jak1/levels/klawwarena).
#
#   python scripts/enhanced/build_klawwarena.py <ogre-background.glb (decompiler rip_levels: Klaww's rock's pictures)>
import base64
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'custom_assets/jak1/levels/klawwarena'
MISTY_C = (-197.28, 28.0, 958.28)  # Misty's arena floor (metres)
MODEL_NAMES = ['arenalauncher', 'klawwisle', 'klawwshield']

actors = [{
    'trans': list(MISTY_C),
    'etype': 'klaww-master',
    'game_task': 0,
    'quat': [0.0, 0.0, 0.0, 1.0],
    'bsphere': list(MISTY_C) + [60.0],
    'lump': {'name': 'klawwarena-klaww-master-01'},
}]

level = {
    'long_name': 'klawwarena',
    'iso_name': 'KLWARENA',
    'nickname': 'klw',
    'gltf_file': 'custom_assets/jak1/levels/klawwarena/klawwarena.glb',
    'automatic_wall_detection': True,
    'automatic_wall_angle': 45.0,
    'double_sided_collide': False,
    'base_id': 96000,  # (free: pdsarena's 95000, the others below)
    # Klaww: the game's own (Gol and Maia's ogre, Mountain Pass's boss), its pictures with it
    'art_groups': ['ogreboss-ag'],
    'custom_models': MODEL_NAMES,
    # (as pdsarena: Misty's sky page, texture remap and sky; without tpages the drawing crashes)
    'textures': [['misty-vis-alpha']],
    'tex_remap': 'misty',
    'sky': 'misty',
    'tpages': [],
    'ambients': [],
    'actors': actors,
}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'klawwarena.jsonc').write_text(
    "// Jak Living Sky: the Klaww rematch on Misty's arena. Made by scripts/enhanced/build_klawwarena.py: edit there.\n" +
    json.dumps(level, indent=2), encoding='utf-8')

# villagep-obs: target-warp-in is there (as in each village's DGO), and this level takes the village's place beside
# Misty (as pdsarena: see build_pdsarena.py)
# (ogre-part: Mountain Pass's particles, its boulders' trail and blast, for Klaww's own)
gd = ['"villagep-obs.o"', '"ogre-part.o"', '"klawwarena-obs.o"', '"ogreboss-ag.go"'] + ['"%s-ag.go"' % m for m in MODEL_NAMES]
(OUT / 'klawwarena.gd').write_text(
    ";; Jak Living Sky: the Klaww rematch's level (build_klawwarena.py)\n"
    '("KLW.DGO"\n (\n  ' + '\n  '.join(gd + ['"klawwarena.go"']) + '\n  )\n )\n', encoding='utf-8')

# the level's own ground: a tiny mesh 200 m under the arena (never reached: Jak is in Misty), and Klaww's rock, his
# platform at the arena's middle: a rough column of Mountain Pass's rock (its pictures from the decompiler's export
# of the level, rip_levels: ogre-background.glb, the first argument), 10 m over the floor (28 m): out of Jak's reach but
# for the launchers round it, its top room for Klaww in its middle and for Jak round him, its foot down in the floor
ROCK_DEG, ROCK_OUT = 0.0, 0.0         # where (degrees from +z to +x round the arena's middle; metres out)
ROCK_TOP, ROCK_BOTTOM = 36.0, 22.0    # metres
ROCK_R_TOP, ROCK_R_BOTTOM = 8.5, 10.0
SEG, RINGS = 28, 6
TOP_R_MIN = 8.7   # the top's edge, at its narrowest (metres out)


def picture(name):
    d = Path(sys.argv[1]).read_bytes()
    n = int.from_bytes(d[12:16], 'little')
    g = json.loads(d[20:20 + n])
    for m in g['materials']:
        if m.get('name') == name and 'baseColorTexture' in m.get('pbrMetallicRoughness', {}):
            t = g['textures'][m['pbrMetallicRoughness']['baseColorTexture']['index']]
            return g['images'][t['source']]['uri']
    raise SystemExit('no picture ' + name)


rng = np.random.default_rng(7)
ra = math.radians(ROCK_DEG)
rx, rz = MISTY_C[0] + ROCK_OUT * math.sin(ra), MISTY_C[2] + ROCK_OUT * math.cos(ra)
# its rim: a radius for each ring and segment, lumpy (smooth round, a little noise up and down)
bump = np.zeros((RINGS + 1, SEG))
for k in range(1, 4):
    ph = rng.uniform(0, 2 * math.pi, 2)
    for i in range(RINGS + 1):
        for j in range(SEG):
            bump[i, j] += 0.9 / k * math.sin(k * 2 * math.pi * j / SEG + ph[0] + 0.35 * i * k) + \
                          0.4 / k * math.cos(k * 3 * math.pi * j / SEG + ph[1])
bump += rng.normal(0, 0.25, bump.shape)
side_v, side_uv, side_c, side_i = [], [], [], []
for i in range(RINGS + 1):
    f = i / RINGS
    y = ROCK_BOTTOM + f * (ROCK_TOP - ROCK_BOTTOM)
    r0 = ROCK_R_BOTTOM + f * (ROCK_R_TOP - ROCK_R_BOTTOM)
    for j in range(SEG + 1):
        jj = j % SEG
        ang = 2 * math.pi * j / SEG
        r = r0 + bump[i, jj]
        if i == RINGS:
            r = max(r, TOP_R_MIN)  # (room all round for the return ring and its metal edge)
        side_v.append([rx + r * math.sin(ang), y, rz + r * math.cos(ang)])
        side_uv.append([j * (2 * math.pi * r0 / SEG) / 8.0, (ROCK_TOP - y) / 4.0])
        shade = 0.32 + 0.18 * f  # (darker down by the sea)
        side_c.append([shade, shade, shade, 1.0])
for i in range(RINGS):
    for j in range(SEG):
        a0, b0 = i * (SEG + 1) + j, (i + 1) * (SEG + 1) + j
        side_i += [a0, a0 + 1, b0 + 1, a0, b0 + 1, b0]
# its top: a fan from its middle to the top ring, a little uneven
top_v = [[rx, ROCK_TOP + 0.15, rz]]
top_uv = [[0.0, 0.0]]
for j in range(SEG + 1):
    v = side_v[RINGS * (SEG + 1) + j]
    top_v.append([v[0], ROCK_TOP + rng.uniform(-0.1, 0.1) * (j % SEG != 0), v[2]])
    top_uv.append([(v[0] - rx) / 4.0, (v[2] - rz) / 4.0])
top_v[-1][1] = top_v[1][1]
top_c = [[0.5, 0.5, 0.5, 1.0]] * len(top_v)
top_i = []
for j in range(SEG):
    top_i += [0, j + 2, j + 1]
# (faces out: wound so the side's normals point away from its axis, the top's up)


def fix_winding(V, I, out):
    V = np.asarray(V, np.float32)
    I = np.asarray(I, np.uint32).reshape(-1, 3)
    t = V[I]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    flip = np.einsum('ij,ij->i', n, out(t.mean(1))) < 0
    I[flip] = I[flip][:, [0, 2, 1]]
    return I.reshape(-1)


side_i = fix_winding(side_v, side_i, lambda c: np.stack([c[:, 0] - rx, np.zeros(len(c)), c[:, 2] - rz], 1))
top_i = fix_winding(top_v, top_i, lambda c: np.tile([0.0, 1.0, 0.0], (len(c), 1)))


def normals(V, I):
    V = np.asarray(V, np.float32)
    N = np.zeros_like(V)
    t = I.reshape(-1, 3)
    fn = np.cross(V[t[:, 1]] - V[t[:, 0]], V[t[:, 2]] - V[t[:, 0]])
    for k in range(3):
        np.add.at(N, t[:, k], fn)
    return (N / np.maximum(np.linalg.norm(N, axis=1)[:, None], 1e-9)).astype(np.float32)


# the arena's floor made lava (Fire Canyon's cracked magma rock, fcn-magmarock: its collision lava, melt: Jak dies on it), 0.4 m
# over Misty's floor (28-28.5 m) from Klaww's column out under the wall (Misty's towers and stands stand up out of it);
# on it, rock to stand on: a ring of islands well out from the column (three with the launchers' pads:
# klawwarena-obs.gc, *klaww-pad-deg*, *klaww-pad-out*, *klaww-isle-...*: Klaww swats Jak down onto them) and two more
# out to the way in (Jak comes in at 150 degrees, 45 m out: level-info.gc, misty-klaww)
LAVA_Y, LAVA_R0, LAVA_R1 = 28.6, 8.8, 57.0
SAFE_Y = 29.0                       # the rock's top
# (the ring's islands 5.8 m round: their neighbours' rims touching, no thin line of lava between them)
ISLES = [(float(deg), 32.0, 5.8) for deg in range(0, 360, 20)] + [(150.0, 38.5, 2.8), (150.0, 45.0, 5.0)]
# (the ring's islands without a launcher's pad (0, 120, 240 degrees) can be blown up by dark eco Klaww: not part of the
# level but objects of their own, klawwisle (klawwarena-obs.gc: klaww-isle), all one shape: the first of them's, its
# middle at its origin, its top at 0; written below, custom_assets/jak1/models/custom_levels/klawwisle.glb)
ISLE_BREAKS = [k for k in range(18) if k * 20 not in (0, 120, 240)]
isle_model = None


def annulus(r0, r1, y, seg, rings, cxz, uvs):
    V, UV, I = [], [], []
    for i in range(rings + 1):
        r = r0 + (r1 - r0) * i / rings
        for j in range(seg + 1):
            an = 2 * math.pi * j / seg
            x, z = cxz[0] + r * math.sin(an), cxz[1] + r * math.cos(an)
            V.append([x, y, z])
            UV.append([(x - cxz[0]) / uvs, (z - cxz[1]) / uvs])
    for i in range(rings):
        for j in range(seg):
            a0, b0 = i * (seg + 1) + j, (i + 1) * (seg + 1) + j
            I += [a0, a0 + 1, b0 + 1, a0, b0 + 1, b0]
    return V, UV, I


def up_faces(V, I):
    return fix_winding(V, I, lambda c: np.tile([0.0, 1.0, 0.0], (len(c), 1)))


# (as Fire Canyon's: its molten coal (fcn-coal, about 7.9 m a picture) and, over it, its slabs of cracked rock,
# glowing at their edges: Fire Canyon's own, a patch of its floor (36 x 38 m by its start, from the decompiler's export
# of the level: fcn-slabs.npz and its pictures, beside the level), laid again and again over the arena, each copy turned
# and mirrored differently, a slab kept where it's whole on the lava (off the islands, the column, the wall); flatter
# than Fire Canyon's (0.45 times as high) and only to look at: the lava under them is what Jak touches)
HERE = Path(__file__).resolve().parents[2] / 'custom_assets/jak1/levels/klawwarena'
lava_v, lava_uv, lava_i = annulus(LAVA_R0, LAVA_R1, LAVA_Y, 96, 24, (MISTY_C[0], MISTY_C[2]), 7.9)
lava_i = up_faces(lava_v, lava_i)
lava_c = [[0.9, 0.9, 0.9, 1.0]] * len(lava_v)

_sl = np.load(HERE / 'fcn-slabs.npz')
_spos, _suv, _scol, _stri, _smat, _scomp = (_sl[k] for k in ('pos', 'uv', 'col', 'tri', 'mat', 'comp'))
_tw, _th = (float(x) for x in _sl['size'])
_ncomp = int(_scomp.max()) + 1
_ctris = [np.nonzero(_scomp == c)[0] for c in range(_ncomp)]
slab = {m: ([], [], [], []) for m in range(3)}   # material: V, UV, C, I
_srng = np.random.default_rng(11)
for gx in range(-2, 2):
    for gz in range(-2, 2):
        rot = int(_srng.integers(4)); mir = bool(_srng.integers(2))
        ox, oz = (gx + 0.5) * _tw, (gz + 0.5) * _th
        for c in range(_ncomp):
            tris = _stri[_ctris[c]]
            pts = _spos[np.unique(tris)]
            if pts[:, 1].max() > 1.3:
                continue  # (a boulder, not a slab)
            cx_, cz_ = pts[:, 0].mean(), pts[:, 2].mean()
            if mir:
                cx_ = -cx_
            for _ in range(rot):
                cx_, cz_ = cz_, -cx_
            wx, wz = ox + cx_, oz + cz_
            rr = math.hypot(wx, wz)
            ext = float(np.hypot(*(pts[:, [0, 2]].max(0) - pts[:, [0, 2]].min(0)))) / 2
            if rr - ext < ROCK_R_BOTTOM + 0.6 or rr + ext > LAVA_R1 - 1.0:
                continue
            if any(math.hypot(wx - out_ * math.sin(math.radians(d)), wz - out_ * math.cos(math.radians(d))) < r_ + ext + 1.7
                   for d, out_, r_ in ISLES):
                continue
            for m in range(3):
                sel = _ctris[c][_smat[_ctris[c]] == m]
                if not len(sel):
                    continue
                t = _stri[sel]
                u = np.unique(t)
                remap = {int(v): k for k, v in enumerate(u)}
                q = _spos[u].astype(float).copy()
                if mir:
                    q[:, 0] = -q[:, 0]
                for _ in range(rot):
                    q[:, 0], q[:, 2] = q[:, 2].copy(), -q[:, 0].copy()
                V, UV, C, I = slab[m]
                base = len(V)
                V += [[MISTY_C[0] + ox + x, LAVA_Y + 0.45 * y, MISTY_C[2] + oz + z] for x, y, z in q]
                UV += _suv[u].tolist()
                C += _scol[u].tolist()
                for a_, b_, c_ in t:
                    tri_ = [remap[int(a_)], remap[int(b_)], remap[int(c_)]]
                    if mir:
                        tri_ = [tri_[0], tri_[2], tri_[1]]
                    I += [base + k for k in tri_]
print('slabs: %d tris' % sum(len(slab[m][3]) // 3 for m in range(3)))


# the rock: tops (rock floor) and sides (rock wall) down into the lava
safe_top_v, safe_top_uv, safe_top_i = [], [], []
safe_side_v, safe_side_uv, safe_side_i = [], [], []


def add(V, UV, I, v, uv, i):
    base = len(V)
    V += v
    UV += uv
    I += [k + base for k in i]


for k_isle, (deg, out_m, rad) in enumerate(ISLES):
    breaks = k_isle in ISLE_BREAKS
    if deg is None:
        ix, iz = MISTY_C[0], MISTY_C[2]
    else:
        da = math.radians(deg)
        ix, iz = MISTY_C[0] + out_m * math.sin(da), MISTY_C[2] + out_m * math.cos(da)
        # (a top: a fan, a little lumpy at its rim)
        seg = 18
        v = [[ix, SAFE_Y + 0.05, iz]]
        rim = [rad + rng.uniform(-0.25, 0.25) for _ in range(seg)]
        for j in range(seg + 1):
            an = 2 * math.pi * j / seg
            v.append([ix + rim[j % seg] * math.sin(an), SAFE_Y, iz + rim[j % seg] * math.cos(an)])
        uv = [[(q[0] - ix) / 4.0, (q[2] - iz) / 4.0] for q in v]
        i = []
        for j in range(seg):
            i += [0, j + 2, j + 1]
        top_piece = (v, uv, list(up_faces(v, i)))
        if not breaks:
            add(safe_top_v, safe_top_uv, safe_top_i, v, uv, list(up_faces(v, i)))
    # (its side: down from the top's rim, a gentle slope into the lava, 1.6 m out (as a ramp: the JET-Board rides up
    # it), then under)
    seg = 48 if deg is None else 18
    v, uv, i = [], [], []
    rings = ((SAFE_Y, 0.0), (LAVA_Y - 0.05, 1.6), (27.4, 1.9))
    for k, (yy, grow) in enumerate(rings):
        for j in range(seg + 1):
            an = 2 * math.pi * j / seg
            r = rad + grow if deg is None else (rim[j % seg] + grow)
            v.append([ix + r * math.sin(an), yy, iz + r * math.cos(an)])
            uv.append([j * (2 * math.pi * rad / seg) / 8.0, (SAFE_Y - yy) / 4.0])
    for k in range(len(rings) - 1):
        o = k * (seg + 1)
        for j in range(seg):
            i += [o + j, o + j + 1, o + seg + 2 + j, o + j, o + seg + 2 + j, o + seg + 1 + j]
    i = list(fix_winding(v, i, lambda c, ix=ix, iz=iz: np.stack([c[:, 0] - ix, np.zeros(len(c)), c[:, 2] - iz], 1)))
    if not breaks:
        add(safe_side_v, safe_side_uv, safe_side_i, v, uv, i)
    elif isle_model is None:
        rel = lambda vs: [[q[0] - ix, q[1] - SAFE_Y, q[2] - iz] for q in vs]
        isle_model = (rel(top_piece[0]), top_piece[1], top_piece[2], rel(v), uv, i)
safe_top_i = np.asarray(safe_top_i, np.uint32)
safe_side_i = np.asarray(safe_side_i, np.uint32)
safe_top_c = [[0.5, 0.5, 0.5, 1.0]] * len(safe_top_v)
safe_side_c = [[0.4, 0.4, 0.4, 1.0]] * len(safe_side_v)


# the pads' collision (unseen: the pads are klawwarena-obs.gc's models, the launcher's disc out of Sentinel Beach, which
# have none): a low cone under each, sitting on its island, its flat top on the disc (klawwarena-obs.gc: *klaww-pad-deg*,
# *klaww-pad-out*, *klaww-pad-up*: the pad's middle 1.9 m over the floor (28 m), the disc's top 0.1 m over that)
PAD_DEG, PAD_OUT, PAD_TOP = (240.0, 120.0, 0.0), 32.0, 28.0 + 1.9 + 0.08
pad_v, pad_i = [], []
for deg in PAD_DEG:
    pa = math.radians(deg)
    px, pz = MISTY_C[0] + PAD_OUT * math.sin(pa), MISTY_C[2] + PAD_OUT * math.cos(pa)
    base = len(pad_v)
    pad_v.append([px, PAD_TOP, pz])
    for ring_r, ring_y in ((2.9, PAD_TOP), (4.1, SAFE_Y - 0.1)):
        for j in range(16):
            an = 2 * math.pi * j / 16
            pad_v.append([px + ring_r * math.sin(an), ring_y, pz + ring_r * math.cos(an)])
    for j in range(16):
        j1 = (j + 1) % 16
        pad_i += [base, base + 1 + j1, base + 1 + j]
        a0, a1, b0, b1 = base + 1 + j, base + 1 + j1, base + 17 + j, base + 17 + j1
        pad_i += [a0, a1, b1, a0, b1, b0]
pad_i = up_faces(pad_v, pad_i)
pad_v = np.asarray(pad_v, np.float32)


# the return ring round Klaww on his rock's top (klawwarena-obs.gc: klaww-ring, its launchers 7.1 m out): a band of
# Precursor blue light, raised a little over the rock's uneven top (its sides down into it), whole all round
RING_R0, RING_R1, RING_TOP = 5.7, 7.9, ROCK_TOP + 0.22
ring_v, ring_uv, ring_i = annulus(RING_R0, RING_R1, RING_TOP, 64, 1, (MISTY_C[0], MISTY_C[2]), 2.0)
ring_i = list(up_faces(ring_v, ring_i))
for rr, sgn in ((RING_R0, -1.0), (RING_R1, 1.0)):
    v, i = [], []
    for k, yy in enumerate((RING_TOP, ROCK_TOP - 0.4)):
        for j in range(65):
            an = 2 * math.pi * j / 64
            v.append([MISTY_C[0] + rr * math.sin(an), yy, MISTY_C[2] + rr * math.cos(an)])
    for j in range(64):
        i += [j, j + 1, 66 + j, j, 66 + j, 65 + j]
    i = fix_winding(v, i, lambda c, sgn=sgn: sgn * np.stack([c[:, 0] - MISTY_C[0], np.zeros(len(c)), c[:, 2] - MISTY_C[2]], 1))
    base = len(ring_v)
    ring_v += v
    ring_uv += [[j / 8.0, k * 0.2] for k in range(2) for j in range(65)]
    ring_i += [x + base for x in i]
ring_i = np.asarray(ring_i, np.uint32)
ring_c = [[0.9, 0.9, 0.9, 1.0]] * len(ring_v)
# its edges, inside and out: Precursor metal (cmn-precursor-metal-edging-01), a little higher than the light
rim_v, rim_uv, rim_i = [], [], []
for (a0, a1) in ((RING_R0 - 0.28, RING_R0), (RING_R1, RING_R1 + 0.25)):
    rt = RING_TOP + 0.1
    v, uv, i = annulus(a0, a1, rt, 64, 1, (MISTY_C[0], MISTY_C[2]), 1.0)
    uv = [[j / 4.0, k * 0.25] for k in range(2) for j in range(65)]
    i = list(up_faces(v, i))
    for rr, sgn in ((a0, -1.0), (a1, 1.0)):
        sv = []
        for yy in (rt, ROCK_TOP - 0.4):
            for j in range(65):
                an = 2 * math.pi * j / 64
                sv.append([MISTY_C[0] + rr * math.sin(an), yy, MISTY_C[2] + rr * math.cos(an)])
        si = []
        for j in range(64):
            si += [j, j + 1, 66 + j, j, 66 + j, 65 + j]
        si = fix_winding(sv, si, lambda c, sgn=sgn: sgn * np.stack([c[:, 0] - MISTY_C[0], np.zeros(len(c)), c[:, 2] - MISTY_C[2]], 1))
        base = len(v)
        v += sv
        uv += [[j / 4.0, 0.25 + k * 0.5] for k in range(2) for j in range(65)]
        i += [x + base for x in si]
    base = len(rim_v)
    rim_v += v
    rim_uv += uv
    rim_i += [x + base for x in i]
rim_i = np.asarray(rim_i, np.uint32)
rim_c = [[0.6, 0.6, 0.6, 1.0]] * len(rim_v)
top_r = [math.hypot(q[0] - rx, q[2] - rz) for q in top_v[1:]]
print('rock top rim: %.2f..%.2f m' % (min(top_r), max(top_r)))


def opaque(uri):
    import base64
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(uri.split(',', 1)[1]))).convert('RGBA')
    im.putalpha(255)
    b = io.BytesIO()
    im.save(b, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


cx, cy, cz = MISTY_C
tiny_v = np.array([[cx - 0.5, cy - 200, cz - 0.5], [cx + 0.5, cy - 200, cz - 0.5], [cx + 0.5, cy - 200, cz + 0.5],
                   [cx - 0.5, cy - 200, cz + 0.5]], np.float32)
tiny_i = np.array([0, 2, 1, 0, 3, 2], np.uint32)
data = bytearray()
views, accs = [], []


def acc(arr, typ, ct, tgt=None, mm=False):
    while len(data) % 4:
        data.append(0)
    v = {'buffer': 0, 'byteOffset': len(data), 'byteLength': arr.nbytes}
    if tgt:
        v['target'] = tgt
    views.append(v)
    data.extend(arr.tobytes())
    a_ = {'bufferView': len(views) - 1, 'componentType': ct, 'count': len(arr), 'type': typ}
    if mm:
        a_['min'] = arr.min(0).tolist()
        a_['max'] = arr.max(0).tolist()
    accs.append(a_)
    return len(accs) - 1


def prim(V, UV, C, I, mat):
    V = np.asarray(V, np.float32)
    at = {'POSITION': acc(V, 'VEC3', 5126, 34962, True), 'NORMAL': acc(normals(V, I), 'VEC3', 5126, 34962),
          'COLOR_0': acc(np.asarray(C, np.float32), 'VEC4', 5126, 34962)}
    if UV is not None:
        at['TEXCOORD_0'] = acc(np.asarray(UV, np.float32), 'VEC2', 5126, 34962)
    p_ = {'attributes': at, 'indices': acc(np.asarray(I, np.uint32), 'SCALAR', 5125, 34963)}
    if mat is not None:
        p_['material'] = mat
    return p_


def fcn_picture(name):
    return opaque('data:image/png;base64,' + base64.b64encode((HERE / (name + '.png')).read_bytes()).decode())


materials = [{'name': 'ogr-rockwall', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0.0}},
             {'name': 'ogr-rock-floor', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 1}, 'metallicFactor': 0.0}},
             {'name': 'fcn-coal', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 2}, 'metallicFactor': 0.0}},
             {'name': 'ogr-precursor-bluelight', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 3}, 'metallicFactor': 0.0}},
             {'name': 'cmn-precursor-metal-edging-01', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 4}, 'metallicFactor': 0.0}},
             {'name': 'fcn-crackedfloor', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 5}, 'metallicFactor': 0.0}},
             {'name': 'fcn-crackedfloor-side', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 6}, 'metallicFactor': 0.0}},
             {'name': 'fcn-crackedfloor-bottom', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 7}, 'metallicFactor': 0.0}}]
# (the lava's collision: lava, melt (goalc/build_level: custom_props_to_pat; collide_common.h: material 12, event 6))
LAVA_PAT = {'set_collision': 1, 'ignore': 0, 'collide_material': 12, 'collide_event': 6, 'collide_mode': 0,
            'nolineofsight': 0, 'noedge': 0, 'nocamera': 0}
gl = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0, 1, 2, 3, 4, 5, 6]}],
      'nodes': [{'name': 'klawwarena', 'mesh': 0}, {'name': 'klaww-rock', 'mesh': 1},
                {'name': 'klaww-lava', 'mesh': 2, 'extras': LAVA_PAT},
                {'name': 'klaww-isles', 'mesh': 3},
                {'name': 'klaww-pads-collision', 'mesh': 4, 'extras': {'set_invisible': 1}},
                {'name': 'klaww-ring', 'mesh': 5},
                {'name': 'klaww-slabs', 'mesh': 6, 'extras': {'set_collision': 1, 'ignore': 1}}],
      'meshes': [{'primitives': [prim(tiny_v, None, np.full((4, 4), 0.5), tiny_i, None)]},
                 {'name': 'klaww-rock', 'primitives': [prim(side_v, side_uv, side_c, side_i, 0),
                                                        prim(top_v, top_uv, top_c, top_i, 1)]},
                 {'name': 'klaww-lava', 'primitives': [prim(lava_v, lava_uv, lava_c, lava_i, 2)]},
                 {'name': 'klaww-isles', 'primitives': [prim(safe_side_v, safe_side_uv, safe_side_c, safe_side_i, 0),
                                                         prim(safe_top_v, safe_top_uv, safe_top_c, safe_top_i, 1)]},
                 {'name': 'klaww-pads-collision',
                  'primitives': [prim(pad_v, None, np.full((len(pad_v), 4), 0.5), pad_i, None)]},
                 {'name': 'klaww-ring', 'primitives': [prim(ring_v, ring_uv, ring_c, ring_i, 3),
                                                        prim(rim_v, rim_uv, rim_c, rim_i, 4)]},
                 {'name': 'klaww-slabs', 'primitives': [prim(slab[m][0], slab[m][1], slab[m][2], np.asarray(slab[m][3], np.uint32), 5 + m)
                                                         for m in range(3) if slab[m][3]]}],
      'materials': materials,
      'textures': [{'source': 0, 'sampler': 0}, {'source': 1, 'sampler': 0}, {'source': 2, 'sampler': 0},
                   {'source': 3, 'sampler': 0}, {'source': 4, 'sampler': 0}, {'source': 5, 'sampler': 0},
                   {'source': 6, 'sampler': 0}, {'source': 7, 'sampler': 0}],
      'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}],
      'images': [{'uri': picture('ogr-rockwall'), 'name': 'ogr-rockwall'},
                 {'uri': picture('ogr-rock-floor'), 'name': 'ogr-rock-floor'},
                 {'uri': fcn_picture('fcn-coal'), 'name': 'fcn-coal'},
                 {'uri': opaque(picture('ogr-precursor-bluelight')), 'name': 'ogr-precursor-bluelight'},
                 {'uri': opaque(picture('cmn-precursor-metal-edging-01')), 'name': 'cmn-precursor-metal-edging-01'},
                 {'uri': fcn_picture('fcn-crackedfloor'), 'name': 'fcn-crackedfloor'},
                 {'uri': fcn_picture('fcn-crackedfloor-side'), 'name': 'fcn-crackedfloor-side'},
                 {'uri': fcn_picture('fcn-crackedfloor-bottom'), 'name': 'fcn-crackedfloor-bottom'}]}
while len(data) % 4:
    data.append(0)
gl['buffers'] = [{'byteLength': len(data)}]
gl['bufferViews'] = views
gl['accessors'] = accs
js = json.dumps(gl).encode()
while len(js) % 4:
    js += b' '
(OUT / 'klawwarena.glb').write_bytes(b'glTF' + (2).to_bytes(4, 'little') +
                                     (12 + 8 + len(js) + 8 + len(data)).to_bytes(4, 'little') +
                                     len(js).to_bytes(4, 'little') + b'JSON' + js +
                                     len(data).to_bytes(4, 'little') + b'BIN\0' + bytes(data))
print('ok', OUT, 'rock at', round(rx, 2), ROCK_TOP, round(rz, 2))


# the islands dark eco Klaww blows up (klawwarena-obs.gc: klaww-isle): one shape for all, drawn (the rock's pictures)
# and collided with (its top and its slope), on the skeleton of the arena's other objects (align, prejoint, main, a
# still "idle": see arenapool_model.py); build-actor "klawwisle" :gen-mesh #t (game.gp)
def write_isle(path):
    tv, tuv, ti, sv, suv, si = isle_model
    dat = bytearray()
    vws, acs = [], []

    def ac(arr, typ, ct, tgt=None, mm=False):
        while len(dat) % 4:
            dat.append(0)
        vw = {'buffer': 0, 'byteOffset': len(dat), 'byteLength': arr.nbytes}
        if tgt:
            vw['target'] = tgt
        vws.append(vw)
        dat.extend(arr.tobytes())
        a_ = {'bufferView': len(vws) - 1, 'componentType': ct, 'count': len(arr), 'type': typ}
        if mm:
            a_['min'] = arr.min(0).tolist()
            a_['max'] = arr.max(0).tolist()
        acs.append(a_)
        return len(acs) - 1

    def skinned(V, UV, I, shade, mat):
        V = np.asarray(V, np.float32)[np.asarray(I)]
        UV = np.asarray(UV, np.float32)[np.asarray(I)]
        e1, e2 = V[1::3] - V[0::3], V[2::3] - V[0::3]
        nn = np.cross(e1, e2)
        nn /= np.maximum(np.linalg.norm(nn, axis=1)[:, None], 1e-9)
        N = np.repeat(nn, 3, axis=0).astype(np.float32)
        C = np.tile(np.array([shade, shade, shade, 1.0], np.float32), (len(V), 1))
        J4 = np.zeros((len(V), 4), np.uint8)
        J4[:, 0] = 2
        W4 = np.zeros((len(V), 4), np.float32)
        W4[:, 0] = 1.0
        return {'attributes': {'POSITION': ac(V, 'VEC3', 5126, 34962, True), 'NORMAL': ac(N, 'VEC3', 5126, 34962),
                               'TEXCOORD_0': ac(UV, 'VEC2', 5126, 34962), 'COLOR_0': ac(C, 'VEC4', 5126, 34962),
                               'JOINTS_0': ac(J4, 'VEC4', 5121, 34962), 'WEIGHTS_0': ac(W4, 'VEC4', 5126, 34962)},
                'indices': ac(np.arange(len(V), dtype=np.uint32), 'SCALAR', 5125, 34963), 'material': mat}

    prims_ = [skinned(sv, suv, si, 0.4, 0), skinned(tv, tuv, ti, 0.5, 1)]
    # (its collision: the same top and slope)
    CV = np.asarray(tv + sv, np.float32)
    CI = np.asarray(list(ti) + [k + len(tv) for k in si], np.uint32)
    CN = np.tile(np.array([0, 1, 0], np.float32), (len(CV), 1))
    col = {'attributes': {'POSITION': ac(CV, 'VEC3', 5126, 34962, True), 'NORMAL': ac(CN, 'VEC3', 5126, 34962)},
           'indices': ac(CI, 'SCALAR', 5125, 34963)}
    a_ibm = ac(np.tile(np.eye(4, dtype=np.float32), (3, 1, 1)).reshape(-1, 16), 'MAT4', 5126)
    a_t = ac(np.array([0.0, 1.0], np.float32), 'SCALAR', 5126, None, True)
    smp, chn = [], []
    for k in range(3):
        smp.append({'input': a_t, 'output': ac(np.zeros((2, 3), np.float32), 'VEC3', 5126), 'interpolation': 'LINEAR'})
        chn.append({'sampler': len(smp) - 1, 'target': {'node': 1 + k, 'path': 'translation'}})
        smp.append({'input': a_t, 'output': ac(np.tile(np.array([0, 0, 0, 1.0], np.float32), (2, 1)), 'VEC4', 5126),
                    'interpolation': 'LINEAR'})
        chn.append({'sampler': len(smp) - 1, 'target': {'node': 1 + k, 'path': 'rotation'}})
    while len(dat) % 4:
        dat.append(0)
    g_ = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0, 1, 4]}],
          'nodes': [{'name': 'klawwisle', 'mesh': 0, 'skin': 0, 'extras': {'set_collision': 1, 'ignore': 1}},
                    {'name': 'align', 'children': [2]}, {'name': 'prejoint', 'children': [3]}, {'name': 'main'},
                    {'name': 'klawwisle-collide', 'mesh': 1, 'extras': {'set_invisible': 1}}],
          'skins': [{'joints': [1, 2, 3], 'inverseBindMatrices': a_ibm, 'skeleton': 1}],
          'animations': [{'name': 'idle', 'samplers': smp, 'channels': chn}],
          'meshes': [{'name': 'klawwisle', 'primitives': prims_}, {'name': 'klawwisle-collide', 'primitives': [col]}],
          'materials': [{'name': 'klawwisle-rockwall', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0.0, 'roughnessFactor': 0.9}},
                        {'name': 'klawwisle-rockfloor', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 1}, 'metallicFactor': 0.0, 'roughnessFactor': 0.9}}],
          'textures': [{'source': 0, 'sampler': 0}, {'source': 1, 'sampler': 0}],
          'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}],
          'images': [{'uri': opaque(picture('ogr-rockwall')), 'name': 'klawwisle-rockwall'},
                     {'uri': opaque(picture('ogr-rock-floor')), 'name': 'klawwisle-rockfloor'}],
          'buffers': [{'byteLength': len(dat)}], 'bufferViews': vws, 'accessors': acs}
    js_ = json.dumps(g_).encode()
    while len(js_) % 4:
        js_ += b' '
    Path(path).write_bytes(b'glTF' + struct.pack('<II', 2, 12 + 8 + len(js_) + 8 + len(dat)) +
                           struct.pack('<I4s', len(js_), b'JSON') + js_ + struct.pack('<I4s', len(dat), b'BIN\0') + bytes(dat))


write_isle(ROOT / 'custom_assets/jak1/models/custom_levels/klawwisle.glb')
print('isle model: breakable', ISLE_BREAKS)


# dark eco Klaww's shield: a sphere of force round him (radius 1: scaled in game), see-through (alpha-blended) purple,
# a grid of brighter lines over it, seen from out and in
def write_shield(path):
    import io
    from PIL import Image
    W_ = 64
    xs = (np.arange(W_) + 0.5) / W_
    gx = np.minimum(xs, 1.0 - xs)[None, :]
    gy = np.minimum(xs, 1.0 - xs)[:, None]
    line = np.exp(-(np.minimum(gx, gy) / 0.035) ** 2)
    import base64

    def png(img):
        b = io.BytesIO()
        Image.fromarray(img.clip(0, 255).round().astype(np.uint8), 'RGBA').save(b, 'PNG')
        return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()
    # (its grid: solid bright lines, the rest cut out; drawn as the game's plants' leaves are)
    lw = np.minimum(gx, gy) < 0.025
    img = np.zeros((W_, W_, 4), np.float32)
    img[..., 0] = 200
    img[..., 1] = 120 + 100 * line
    img[..., 2] = 255
    img[..., 3] = np.where(lw, 255, 0)
    uri = png(img)
    # (its skin: see-through purple)
    img2 = np.zeros((W_, W_, 4), np.float32)
    # (soft swirls of brighter purple over it, as energy: no lines)
    yy, xx = np.mgrid[0:W_, 0:W_] / W_ * 2 * math.pi
    # (a bubble's sheen: bands of purple, pink and blue, two of them turning against each other in game)
    sw = 0.5 + 0.25 * np.sin(xx + 2 * np.sin(yy)) + 0.25 * np.sin(2 * yy + np.sin(2 * xx))
    hue = 0.5 + 0.5 * np.sin(3 * xx + 2 * np.sin(yy))
    img2[..., 0] = 120 + 110 * sw * hue
    img2[..., 1] = 30 + 60 * sw * (1 - hue) + 40 * sw
    img2[..., 2] = 210 + 45 * sw
    img2[..., 3] = 15 + 70 * sw ** 2
    uri2 = png(img2)
    NU, NV = 32, 16
    V, UV, N = [], [], []
    for j in range(NV + 1):
        th = math.pi * j / NV
        for i in range(NU + 1):
            ph = 2 * math.pi * i / NU
            p_ = [math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)]
            V.append(p_)
            N.append(p_)
            UV.append([i * 6.0 / NU, j * 3.0 / NV])
    I = []
    for j in range(NV):
        for i in range(NU):
            a, b_, c, d = j * (NU + 1) + i, j * (NU + 1) + i + 1, (j + 1) * (NU + 1) + i, (j + 1) * (NU + 1) + i + 1
            I += [a, c, b_, b_, c, d]
    # (both sides: the inside faces, the same triangles turned)
    I = I + [I[3 * (k // 3) + (2 - k % 3)] for k in range(len(I))]
    V = np.asarray(V, np.float32)[np.asarray(I)]
    UV = np.asarray(UV, np.float32)[np.asarray(I)]
    N = np.asarray(N, np.float32)[np.asarray(I)]
    dat = bytearray()
    vws, acs = [], []

    def ac(arr, typ, ct, tgt=None, mm=False):
        while len(dat) % 4:
            dat.append(0)
        vw = {'buffer': 0, 'byteOffset': len(dat), 'byteLength': arr.nbytes}
        if tgt:
            vw['target'] = tgt
        vws.append(vw)
        dat.extend(arr.tobytes())
        a_ = {'bufferView': len(vws) - 1, 'componentType': ct, 'count': len(arr), 'type': typ}
        if mm:
            a_['min'] = arr.min(0).tolist()
            a_['max'] = arr.max(0).tolist()
        acs.append(a_)
        return len(acs) - 1

    C = np.tile(np.array([1.0, 1.0, 1.0, 1.0], np.float32), (len(V), 1))
    J4 = np.zeros((len(V), 4), np.uint8)
    J4[:, 0] = 2
    W4 = np.zeros((len(V), 4), np.float32)
    W4[:, 0] = 1.0
    prim = {'attributes': {'POSITION': ac(V, 'VEC3', 5126, 34962, True), 'NORMAL': ac(N, 'VEC3', 5126, 34962),
                           'TEXCOORD_0': ac(UV, 'VEC2', 5126, 34962), 'COLOR_0': ac(C, 'VEC4', 5126, 34962),
                           'JOINTS_0': ac(J4, 'VEC4', 5121, 34962), 'WEIGHTS_0': ac(W4, 'VEC4', 5126, 34962)},
            'indices': ac(np.arange(len(V), dtype=np.uint32), 'SCALAR', 5125, 34963), 'material': 0}
    prim2 = dict(prim, material=1)
    a_ibm = ac(np.tile(np.eye(4, dtype=np.float32), (3, 1, 1)).reshape(-1, 16), 'MAT4', 5126)
    a_t = ac(np.array([0.0, 1.0], np.float32), 'SCALAR', 5126, None, True)
    smp, chn = [], []
    for k in range(3):
        smp.append({'input': a_t, 'output': ac(np.zeros((2, 3), np.float32), 'VEC3', 5126), 'interpolation': 'LINEAR'})
        chn.append({'sampler': len(smp) - 1, 'target': {'node': 1 + k, 'path': 'translation'}})
        smp.append({'input': a_t, 'output': ac(np.tile(np.array([0, 0, 0, 1.0], np.float32), (2, 1)), 'VEC4', 5126),
                    'interpolation': 'LINEAR'})
        chn.append({'sampler': len(smp) - 1, 'target': {'node': 1 + k, 'path': 'rotation'}})
    while len(dat) % 4:
        dat.append(0)
    g_ = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0, 1]}],
          'nodes': [{'name': 'klawwshield', 'mesh': 0, 'skin': 0},
                    {'name': 'align', 'children': [2]}, {'name': 'prejoint', 'children': [3]}, {'name': 'main'}],
          'skins': [{'joints': [1, 2, 3], 'inverseBindMatrices': a_ibm, 'skeleton': 1}],
          'animations': [{'name': 'idle', 'samplers': smp, 'channels': chn}],
          'meshes': [{'name': 'klawwshield', 'primitives': [prim2]}],
          'materials': [{'name': 'klawwshield-grid', 'alphaMode': 'MASK', 'alphaCutoff': 0.5, 'doubleSided': True,
                         'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0.0}},
                        {'name': 'klawwshield-field', 'alphaMode': 'BLEND', 'doubleSided': True,
                         'pbrMetallicRoughness': {'baseColorTexture': {'index': 1}, 'metallicFactor': 0.0}}],
          'textures': [{'source': 0, 'sampler': 0}, {'source': 1, 'sampler': 0}],
          'samplers': [{'magFilter': 9729, 'minFilter': 9729, 'wrapS': 10497, 'wrapT': 10497}],
          'images': [{'uri': uri, 'name': 'klawwshield-grid'}, {'uri': uri2, 'name': 'klawwshield-field'}],
          'buffers': [{'byteLength': len(dat)}], 'bufferViews': vws, 'accessors': acs}
    js_ = json.dumps(g_).encode()
    while len(js_) % 4:
        js_ += b' '
    Path(path).write_bytes(b'glTF' + struct.pack('<II', 2, 12 + 8 + len(js_) + 8 + len(dat)) +
                           struct.pack('<I4s', len(js_), b'JSON') + js_ + struct.pack('<I4s', len(dat), b'BIN\0') + bytes(dat))


write_shield(ROOT / 'custom_assets/jak1/models/custom_levels/klawwshield.glb')
print('shield model')
