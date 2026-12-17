"""Jak Living Sky: Jak 2's Dark Jak animations on Jak 1's Jak, the JET-Board's way (Hat Kid's The JET-Board
Legacy: Jak 2's joint values as they are, his board animations on Jak 1's Jak as they're played). Jak 2's Jak
(jakb) has Jak 1's skeleton, the same joints by name and of the same lengths in his animations: each joint's turn
copied as it is, its offset from its parent Jak 1's own (only main's, his height and his moves, Jak 2's as it
is); Jak 2's waist_prog (between main and upper_body) put into upper_body's turn; Jak 1's trouser joints moved as the thighs
and knees they're twins of; Jak 1's other own joints (straps, face) left as they are. Written into the nap's glb
(Jak 1's skeleton, one tiny triangle), for (build-actor "darkjak2" :master-art-group "eichar-ag") in game.gp.

    python scripts/enhanced/darkjak2_anims.py <jakb-lod0.glb (Jak 2 decompiler rip)> <jak-nap.glb> <out.glb>

Needs a Jak 2 ISO of the player's own to make the rip (the extractor, rip_levels on GAME.CGO).
"""
import json
import struct
import sys

import numpy as np

# Jak 2's animations taken, and their names on Jak 1 (eichar-...)
ANIMS = ["darkjak-bomb-pre", "darkjak-bomb", "darkjak-bomb-loop", "darkjak-bomb-land", "darkjak-bomb-end",
         # (his moves: standing, walking, running, jumping, landing)
         "darkjak-stance", "darkjak-walk", "darkjak-run", "darkjak-jump", "darkjak-jump-land",
         # (his attacks: the spin, the punches' combo)
         "darkjak-attack-spin", "darkjak-attack-spin-end",
         "darkjak-attack-combo1", "darkjak-attack-combo1-end", "darkjak-attack-combo1b", "darkjak-attack-combo1b-end",
         "darkjak-attack-combo2", "darkjak-attack-combo2-end", "darkjak-attack-combo3c", "darkjak-attack-combo3c-end"]
# (the attacks' align channel, how far he's carried forward: Jak 2's, which the rip leaves out, from the extractor's
# log (JLS_ALIGN_LOG=jakb-darkjak, decompiler/level_extractor/fr3_to_gltf.cpp), "[align-anim] <name> frames <n> speed
# <s> ..." and "[align] <name> <frame> <x> <y> <z> [yaw <degrees>]" (meters): the 4th argument). The spin's is a turn:
# his whirl, near three times round, is its align channel's (each of its frames 173 degrees on, the short way)
ALIGNED = ["darkjak-attack-combo1", "darkjak-attack-combo1b", "darkjak-attack-combo2", "darkjak-attack-combo3c",
           "darkjak-attack-spin"]


def read_align(path):
    speed, frames = {}, {}
    if not path:
        return speed, frames
    for line in open(path, encoding="utf-8"):
        w = line.split()
        if "[align-anim]" in w:
            i = w.index("[align-anim]")
            speed[w[i + 1]] = float(w[i + 5])
        elif "[align]" in w:
            i = w.index("[align]")
            yaw = float(w[w.index("yaw") + 1]) if "yaw" in w else 0.0
            frames.setdefault(w[i + 1], []).append([float(x) for x in w[i + 3:i + 6]] + [yaw])
    # (the turn unwound: each step the short way round, as the game goes from one frame's to the next)
    for k, fr in frames.items():
        for j in range(1, len(fr)):
            d = (fr[j][3] - fr[j - 1][3] + 180.0) % 360.0 - 180.0
            fr[j][3] = fr[j - 1][3] + d
    return speed, frames
FPS = 60.0
# Jak 1's trouser joints and the leg joint each moves as
FOLLOW = {"pantsLthigh": "Lthigh", "shirtLthigh": "Lthigh", "pantsLknee": "Lknee",
          "pantsRthigh": "Rthigh", "shirtRthigh": "Rthigh", "pantsRknee": "Rknee"}


def read_glb(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    off = 20 + n
    bl = struct.unpack("<I", b[off:off + 4])[0]
    return j, b[off + 8:off + 8 + bl]


def acc(j, binary, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    return np.frombuffer(binary, dtype=np.float32, count=a["count"] * n,
                         offset=bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], n)


def q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def sample(times, vals, t, quat):
    """a channel's value at time t (linear; quaternions nlerped the short way)"""
    if len(times) == 1 or t <= times[0]:
        return vals[0].astype(float)
    if t >= times[-1]:
        return vals[-1].astype(float)
    k = int(np.searchsorted(times, t)) - 1
    a, b = vals[k].astype(float), vals[k + 1].astype(float)
    x = (t - times[k]) / (times[k + 1] - times[k])
    if quat:
        if np.dot(a, b) < 0:
            b = -b
        v = a + (b - a) * x
        return v / np.linalg.norm(v)
    return a + (b - a) * x


def m2q(m):
    t = np.trace(m)
    if t > 0:
        r = np.sqrt(1 + t) * 2
        return np.array([(m[2, 1] - m[1, 2]) / r, (m[0, 2] - m[2, 0]) / r, (m[1, 0] - m[0, 1]) / r, r / 4])
    i = int(np.argmax(np.diag(m)))
    j_, k = (i + 1) % 3, (i + 2) % 3
    r = np.sqrt(1 + m[i, i] - m[j_, j_] - m[k, k]) * 2
    q = np.zeros(4)
    q[i] = r / 4
    q[j_] = (m[j_, i] + m[i, j_]) / r
    q[k] = (m[k, i] + m[i, k]) / r
    q[3] = (m[k, j_] - m[j_, k]) / r
    return q / np.linalg.norm(q)


def bind_rot(j, binary):
    """each joint's turn in the bind pose (its scale taken out)"""
    out = {}
    for n, m in bind_world(j, binary).items():
        r = m[:3, :3]
        out[n] = r / np.linalg.norm(r, axis=0)
    return out


def bind_world(j, binary):
    sk = j["skins"][0]
    ibm = acc(j, binary, sk["inverseBindMatrices"]).reshape(-1, 4, 4)
    return {j["nodes"][ji]["name"]: np.linalg.inv(ibm[k].T) for k, ji in enumerate(sk["joints"])}


def main():
    src, nap, out = sys.argv[1:4]
    al_speed, al_frames = read_align(sys.argv[4] if len(sys.argv) > 4 else None)
    j2, b2 = read_glb(src)
    jn, bn = read_glb(nap)
    nodes = jn["nodes"]
    joints = jn["skins"][0]["joints"]
    blob = bytearray(bn)
    accs, views = jn["accessors"], jn["bufferViews"]
    # (an "align" joint first, as Jak's own skeleton has (eichar: align, prejoint, main, ...): without it build-actor
    # puts its own two in front and every joint of these animations lands on the next one of Jak's, main's moves on
    # upper_body's and so on, Jak crumpled and small)
    if nodes[joints[0]]["name"] != "align":
        pj = joints[0]
        for nd in nodes:
            if pj in nd.get("children", []):
                nd["children"] = [len(nodes) if c == pj else c for c in nd["children"]]
        nodes.append({"name": "align", "children": [pj]})
        sk = jn["skins"][0]
        ibm = acc(jn, bn, sk["inverseBindMatrices"]).ravel().tolist()
        while len(blob) % 4:
            blob.append(0)
        data = np.asarray(list(np.eye(4).ravel()) + ibm, np.float32).tobytes()
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        accs.append({"bufferView": len(views) - 1, "componentType": 5126, "count": len(joints) + 1, "type": "MAT4"})
        sk["inverseBindMatrices"] = len(accs) - 1
        sk["joints"] = [len(nodes) - 1] + joints
        if sk.get("skeleton") == pj:
            sk["skeleton"] = len(nodes) - 1
        joints = sk["joints"]

    def add(arr, kind, count, extra=None):
        while len(blob) % 4:
            blob.append(0)
        data = np.asarray(arr, np.float32).tobytes()
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        a = {"bufferView": len(views) - 1, "componentType": 5126, "count": count, "type": kind}
        if extra:
            a.update(extra)
        accs.append(a)
        return len(accs) - 1

    # (the joints' axes: Jak 2's and Jak 1's aren't all the same way round in the bind pose (the right thigh and knee
    # half a turn about the leg, the ankles and the left knee 65 to 130 degrees, the hair's): a joint's turn is
    # taken over in Jak 1's axes, D = (Jak 2's bind)^T (Jak 1's bind), L1 = Dparent^T L2 D; as they were copied
    # as they are his legs twisted in pieces, his trousers and boots apart)
    r1, r2 = bind_rot(jn, bytes(blob)), bind_rot(j2, b2)
    D = {nm: r2[nm].T @ r1[nm] for nm in r1 if nm in r2}
    parent = {}
    for i_, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent[nodes[c]["name"]] = nd["name"]
    I3 = np.eye(3)

    def retarget(nm, q):
        if nm not in D:
            return q
        dp = D.get(parent.get(nm), I3)
        return m2q(dp.T @ q2m(q) @ D[nm])

    def retarget_scale(nm, sc):
        if nm not in D:
            return sc
        return (D[nm].T ** 2) @ np.asarray(sc, float)

    anims = []
    for name in ANIMS:
        a = [x for x in j2["animations"] if x["name"] == "jakb-" + name][0]
        ch = {}
        end = 0.0
        for c in a["channels"]:
            s = a["samplers"][c["sampler"]]
            t = acc(j2, b2, s["input"]).ravel()
            ch[(j2["nodes"][c["target"]["node"]]["name"], c["target"]["path"])] = (t, acc(j2, b2, s["output"]))
            end = max(end, float(t[-1]))
        n = int(round(end * FPS)) + 1
        times = [f / FPS for f in range(n)]
        tacc = add(times, "SCALAR", n, {"min": [0.0], "max": [times[-1]]})
        samplers, channels = [], []
        vals_of = {}
        for i in joints:
            nd = nodes[i]
            nm = nd["name"]
            rest_t = np.array(nd.get("translation", [0, 0, 0]), float)
            rest_q = np.array(nd.get("rotation", [0, 0, 0, 1]), float)
            ts, qs, ss = [], [], []
            for t in times:
                tr, q = rest_t, rest_q
                if (nm, "rotation") in ch:
                    q = sample(*ch[(nm, "rotation")], t, True)
                    # (Jak 2's waist joint, between main and upper_body: its turn upper_body's)
                    if nm == "upper_body" and ("waist_prog", "rotation") in ch:
                        q = qmul(sample(*ch[("waist_prog", "rotation")], t, True), q)
                    q = retarget(nm, q)
                if nm == "main" and ("main", "translation") in ch:
                    tr = sample(*ch[("main", "translation")], t, False)
                if nm == "align" and name in ALIGNED and ("jakb-" + name) in al_frames:
                    fr = np.array(al_frames["jakb-" + name], float)
                    ft = np.arange(len(fr)) / (60.0 * al_speed["jakb-" + name])
                    tr = sample(ft, fr[:, :3], t, False)
                    y = np.radians(sample(ft, fr[:, 3:4], t, False)[0]) / 2
                    q = np.array([0.0, np.sin(y), 0.0, np.cos(y)])
                if qs and np.dot(q, qs[-1]) < 0:
                    q = -q
                ts.append(tr)
                qs.append(q)
                # (Jak 2's own scale of the joint, where it has one: his claws (hands and fingers up to 2.6 times),
                # long forearms, hair, neck, legs in the attacks, his chest breathing in the stance)
                if nm not in ("prejoint", "align") and (nm, "scale") in ch:
                    ss.append(retarget_scale(nm, sample(*ch[(nm, "scale")], t, False)))
                else:
                    ss.append(None)
            # (prejoint 1.4 times, as every one of Jak 1's own animations has it (its prejoint matrix, which the rip
            # leaves out: the extractor's log, JLS_ALIGN_LOG=eichar-); at 1 he's drawn small)
            sc = [1.4, 1.4, 1.4] if nm in ("prejoint", "align") else nd.get("scale", [1, 1, 1])
            ss = [sc if s is None else s for s in ss]
            vals_of[nm] = (i, ts, qs, ss)
        # (Jak 1's trousers: their own joints, the thighs' and knees' twins (as Jak 1's animations have them: in every
        # one of them where the thigh and knee are), which Jak 2 hasn't; left still they stayed behind as his legs
        # moved, his trousers and knees apart from his legs)
        for twin, leg in FOLLOW.items():
            if twin in vals_of and leg in vals_of:
                vals_of[twin] = (vals_of[twin][0],) + vals_of[leg][1:]
        for nm, (i, ts, qs, ss) in vals_of.items():
            for path, kind, vals in (("translation", "VEC3", ts), ("rotation", "VEC4", qs),
                                     ("scale", "VEC3", ss)):
                samplers.append({"input": tacc, "interpolation": "LINEAR",
                                 "output": add(np.array(vals, float).ravel(), kind, n)})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": i, "path": path}})
        anims.append({"name": "eichar-" + name, "samplers": samplers, "channels": channels})
        print(name, n, "frames")
    jn["animations"] = anims
    nodes[0]["name"] = "darkjak2"
    for m in jn["meshes"]:
        m["name"] = "darkjak2"
    jn["buffers"] = [{"byteLength": len(blob)}]
    js = json.dumps(jn, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    while len(blob) % 4:
        blob.append(0)
    with open(out, "wb") as fo:
        fo.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
        fo.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fo.write(struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))
    print("ok")


main()
