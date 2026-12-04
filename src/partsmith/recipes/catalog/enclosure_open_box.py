# title: Electronics Enclosure Open Box with Heat-Set Bosses
# tags: enclosure, box, electronics, housing, heatset, m3, shell
# description: Shelled electronics enclosure with 2.4 mm walls, M3 heat-set bosses, and cable port.

from cadkit import assemble, box, chamfer_base, fillet_edges, heatset_boss, hole, place, shell

PARAMS = {
    "width": 84.0,
    "depth": 60.0,
    "height": 26.0,
    "wall": 2.4,
    "corner_r": 5.0,
    "insert_size": "M3",
    "boss_h": 20.0,
    "port_dia": 10.0,
}


def build(p):
    """Build a shelled electronics enclosure with corner heat-set bosses and teardrop port."""
    w = float(p["width"])
    d = float(p["depth"])
    h = float(p["height"])
    wall = float(p["wall"])
    corner_r = float(p["corner_r"])
    boss_h = min(float(p["boss_h"]), h - wall)
    port_dia = float(p["port_dia"])

    outer = fillet_edges(box("enclosure_body", w, d, h), axis="Z", r=corner_r)
    body = shell(outer, open_faces="+Z", thickness=wall)

    port_z = max(wall + port_dia * 0.5 + 2.0, h * 0.55)
    port_z_off = port_z - h * 0.5
    body = hole(body, "-X", dia=port_dia, depth=wall + 2.0, pos=(0.0, port_z_off), teardrop=True)
    body = chamfer_base(body, r=0.4)

    bx = w * 0.5 - wall - 5.5
    by = d * 0.5 - wall - 5.5
    hole_depth = min(8.0, boss_h - 2.0)
    boss_specs = [
        (-bx, -by, "boss_fl"),
        (bx, -by, "boss_fr"),
        (-bx, by, "boss_rl"),
        (bx, by, "boss_rr"),
    ]
    bosses = [
        place(
            heatset_boss(name, m_size=str(p["insert_size"]), h=boss_h, hole_depth=hole_depth),
            x=x_pos,
            y=y_pos,
            z=wall,
        )
        for x_pos, y_pos, name in boss_specs
    ]
    return assemble(body, bosses, name="electronics_enclosure")
