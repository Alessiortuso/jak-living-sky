# Jak Living Sky: the blue eco launcher's pad (the round Precursor disc on the ground, under the game's own launcher),
# for the arena's Klaww rematch (misty-obs.gc). In the game it is no object of its own but part of each level's
# scenery: here Sentinel Beach's (its tie "bch-launcher", launcher-16), cut out of the decompiler's export of the
# level (rip_levels: decompiler_out/jak1/levels/beach/beach-background.glb), its top's middle at the origin (the
# launcher's spot), drawn whole (opaque), no collision (it sits in the ground, its top a hand above it).
#
#   python -I scripts/enhanced/arenalauncher_model.py custom_assets/jak1/models <beach-background.glb>
#
# Writes custom_levels/arenalauncher.glb (build-actor, the fight's level's custom_models); the skeleton as
# arenapool's (align, prejoint, main, a still "idle": see arenapool_model.py).
import json
import os
import struct
import sys

import numpy as np

OUT = sys.argv[1]
SRC = sys.argv[2]
NAME = 'arenalauncher'
MESH = 'bch-launcher.mb'      # the tie's prototype (all four of the beach's in one mesh, in the level's place)
SPOT = (-244.22, 30.72, -332.55)  # launcher-16 (metres): the one cut out
REACH = 4.5                   # metres round it: its triangles

d = open(SRC, 'rb').read()
n = struct.unpack('<I', d[12:16])[0]
g = json.loads(d[20:20 + n])
BIN = 20 + n + 8
CT = {5126: np.float32, 5121: np.uint8, 5123: np.uint16, 5125: np.uint32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def acc(i):
    a = g['accessors'][i]
    v = g['bufferViews'][a['bufferView']]
    ct, k = CT[a['componentType']], NC[a['type']]
    o = BIN + v.get('byteOffset', 0) + a.get('byteOffset', 0)
    st = v.get('byteStride', 0) or np.dtype(ct).itemsize * k
    raw = np.frombuffer(d, np.uint8, count=st * (a['count'] - 1) + np.dtype(ct).itemsize * k, offset=o)
    idx = np.arange(a['count'])[:, None] * st + np.arange(np.dtype(ct).itemsize * k)
    x = raw[idx].copy().view(ct).reshape(a['count'], k)
    return x


def opaque(uri):
    # the tie's pictures are envmapped ones: their alpha is the shine's strength, not see-through (in the game it's
    # drawn whole). Exported as it is, most of the rock and the metal went see-through: alpha full everywhere
    import base64
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(uri.split(',', 1)[1]))).convert('RGBA')
    im.putalpha(255)
    out = io.BytesIO()
    im.save(out, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(out.getvalue()).decode()


def node_of(mesh_index):
    for nd in g['nodes']:
        if nd.get('mesh') == mesh_index:
            return nd
    return {}


mi = next(k for k, nd in enumerate(g['nodes']) if nd.get('name') == MESH and 'mesh' in nd)
mi = g['nodes'][mi]['mesh']
assert not any(k in node_of(mi) for k in ('matrix', 'translation', 'rotation', 'scale')), 'the tie in place, not moved'
c = np.array(SPOT)
parts = []  # (material name, picture's uri, positions, uvs, colours)
for p in g['meshes'][mi]['primitives']:
    mat = g['materials'][p['material']]
    tex = g['textures'][mat['pbrMetallicRoughness']['baseColorTexture']['index']]
    uri = opaque(g['images'][tex['source']]['uri'])
    P = acc(p['attributes']['POSITION']).astype(np.float64)
    UV = acc(p['attributes']['TEXCOORD_0']).astype(np.float32)
    ca = g['accessors'][p['attributes']['COLOR_0']]
    C = acc(p['attributes']['COLOR_0']).astype(np.float32) / {5126: 1.0, 5121: 255.0, 5123: 65535.0}[ca['componentType']]
    I = acc(p['indices']).reshape(-1, 3)
    cen = P[I].mean(1)
    keep = np.hypot(cen[:, 0] - c[0], cen[:, 2] - c[2]) < REACH
    I = I[keep].reshape(-1)
    C = C[I]
    C[:, 3] = 1.0
    parts.append([NAME + '-' + mat['name'].replace('-envmap', ''), uri, P[I], UV[I], C.astype(np.float32)])

# its middle: the middle of its rim (the metal), its top (the launcher's height) at 0
ALL = np.concatenate([q for _, _, q, _, _ in parts])
mid = (ALL.min(0) + ALL.max(0)) / 2
for q in parts:
    q[2] = (q[2] - np.array([mid[0], c[1], mid[2]])).astype(np.float32)
ALL = np.concatenate([q for _, _, q, _, _ in parts])
lo, hi = ALL.min(0), ALL.max(0)


def write_glb(path):
    data = bytearray()
    views, accs, mats, texs, imgs, prims = [], [], [], [], [], []

    def add(blob, target=None):
        while len(data) % 4:
            data.append(0)
        vw = {'buffer': 0, 'byteOffset': len(data), 'byteLength': len(blob)}
        if target:
            vw['target'] = target
        views.append(vw)
        data.extend(blob)
        return len(views) - 1

    def ac(arr, typ, ct, target, mm=False):
        a = {'bufferView': add(arr.tobytes(), target), 'componentType': ct, 'count': len(arr), 'type': typ}
        if mm:
            a['min'] = arr.min(0).tolist()
            a['max'] = arr.max(0).tolist()
        accs.append(a)
        return len(accs) - 1

    for k, (mname, uri, P, UV, C) in enumerate(parts):
        e1, e2 = P[1::3] - P[0::3], P[2::3] - P[0::3]
        nn = np.cross(e1, e2)
        nn /= np.maximum(np.linalg.norm(nn, axis=1)[:, None], 1e-9)
        N = np.repeat(nn, 3, axis=0).astype(np.float32)
        J4 = np.zeros((len(P), 4), np.uint8)
        J4[:, 0] = 2  # (all on main)
        W4 = np.zeros((len(P), 4), np.float32)
        W4[:, 0] = 1.0
        imgs.append({'uri': uri, 'name': mname})
        texs.append({'source': k, 'sampler': 0})
        mats.append({'name': mname, 'alphaMode': 'OPAQUE', 'doubleSided': True,
                     'pbrMetallicRoughness': {'baseColorTexture': {'index': k}, 'metallicFactor': 0.0,
                                              'roughnessFactor': 0.9}})
        # (in pieces of at most 255 corners)
        for c0 in range(0, len(P), 255):
            sl = slice(c0, c0 + 255)
            n = len(P[sl])
            prims.append({'attributes': {'POSITION': ac(P[sl], 'VEC3', 5126, 34962, True),
                                         'NORMAL': ac(N[sl], 'VEC3', 5126, 34962),
                                         'TEXCOORD_0': ac(UV[sl], 'VEC2', 5126, 34962),
                                         'COLOR_0': ac(C[sl], 'VEC4', 5126, 34962),
                                         'JOINTS_0': ac(J4[sl], 'VEC4', 5121, 34962),
                                         'WEIGHTS_0': ac(W4[sl], 'VEC4', 5126, 34962)},
                          'indices': ac(np.arange(n, dtype=np.uint32), 'SCALAR', 5125, 34963), 'material': k})
    ibm = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    a_ibm = ac(ibm.reshape(-1, 16), 'MAT4', 5126, None)
    a_t = ac(np.array([0.0, 1.0], np.float32), 'SCALAR', 5126, None, True)
    smp, chn = [], []
    for k in range(3):
        smp.append({'input': a_t, 'output': ac(np.zeros((2, 3), np.float32), 'VEC3', 5126, None), 'interpolation': 'LINEAR'})
        chn.append({'sampler': len(smp) - 1, 'target': {'node': 1 + k, 'path': 'translation'}})
        smp.append({'input': a_t, 'output': ac(np.tile(np.array([0, 0, 0, 1.0], np.float32), (2, 1)), 'VEC4', 5126, None),
                    'interpolation': 'LINEAR'})
        chn.append({'sampler': len(smp) - 1, 'target': {'node': 1 + k, 'path': 'rotation'}})
    while len(data) % 4:
        data.append(0)
    gl = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0, 1]}],
          'nodes': [{'name': NAME, 'mesh': 0, 'skin': 0},
                    {'name': 'align', 'children': [2]}, {'name': 'prejoint', 'children': [3]}, {'name': 'main'}],
          'skins': [{'joints': [1, 2, 3], 'inverseBindMatrices': a_ibm, 'skeleton': 1}],
          'animations': [{'name': 'idle', 'samplers': smp, 'channels': chn}],
          'meshes': [{'name': NAME, 'primitives': prims}],
          'materials': mats, 'textures': texs, 'samplers': [{'magFilter': 9729, 'minFilter': 9987}], 'images': imgs,
          'buffers': [{'byteLength': len(data)}], 'bufferViews': views, 'accessors': accs}
    js = json.dumps(gl).encode()
    while len(js) % 4:
        js += b' '
    out = (b'glTF' + struct.pack('<II', 2, 12 + 8 + len(js) + 8 + len(data)) + struct.pack('<I4s', len(js), b'JSON') +
           js + struct.pack('<I4s', len(data), b'BIN\0') + bytes(data))
    open(path, 'wb').write(out)



write_glb(os.path.join(OUT, 'custom_levels', NAME + '.glb'))
print('ok', sum(len(p[2]) for p in parts) // 3, 'triangles; size', (hi - lo).round(2), 'from', lo.round(2), 'to', hi.round(2))
