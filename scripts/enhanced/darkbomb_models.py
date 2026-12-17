"""Jak Living Sky: the Dark Blast's two Jak 2 models (its dark eco dome, bomb-blast, and its white shockwave,
generic-blast), from a Jak 2 rip, renamed for build-actor (custom_levels/darkbomb.glb and darkshock.glb; game.gp).

    python scripts/enhanced/darkbomb_models.py <rip's levels/common folder> <out folder>

Needs a Jak 2 ISO of the player's own to make the rip (the extractor, rip_levels on GAME.CGO).
"""
import json
import struct
import sys

PAIRS = [("collectables-bomb-blast-lod0", "darkbomb"), ("collectables-generic-blast-lod0", "darkshock")]


def main():
    src, out = sys.argv[1:3]
    for old, new in PAIRS:
        b = open("%s/%s.glb" % (src, old), "rb").read()
        n = struct.unpack("<I", b[12:16])[0]
        j = json.loads(b[20:20 + n])
        rest = b[20 + n:]
        j["nodes"][0]["name"] = new
        for m in j["meshes"]:
            m["name"] = new
        # its animation, Jak 2's own: the dome up and out, then flat over the ground and out further; the
        # shockwave's rings out
        for an in j.get("animations", []):
            an["name"] = new + "-idle"
        # (the dome: added to what's behind it, a glow, as Jak 2 draws it (its rip has it opaque); extras "blend",
        # common/util/gltf_util.cpp)
        for m in j["materials"]:
            if m.get("name") == "bomb-gradient-envmap":
                m["alphaMode"] = "BLEND"
                m["extras"] = {"blend": "add"}
            # (the shockwave's white: added too, by its alpha, as Jak 2's (its rip: "BLEND", drawn opaque white))
            if m.get("name") == "common-white":
                m["extras"] = {"blend": "add-alpha"}
        js = json.dumps(j, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        with open("%s/%s.glb" % (out, new), "wb") as fo:
            fo.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + len(rest)))
            fo.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
            fo.write(rest)
        # (its mesh: into the common level, as the extractor takes it from models/common (darkpump's too))
        import shutil
        shutil.copy("%s/%s.glb" % (out, new), "%s/../common/%s-lod0.glb" % (out, new))
        print(new, "ok")


main()
