# title: L-Bracket with Gusset & Teardrop Holes
# tags: bracket, l_bracket, mount, gusset, teardrop, m3
# description: 90-deg mounting bracket with M3 base holes, teardrop holes, and 45-deg gusset.

from cadkit import add, assemble, box, chamfer_base, hole, place, sketch_extrude

PARAMS = {
    "width": 50.0,
    "base_length": 45.0,
    "wall_height": 45.0,
    "thickness": 4.0,
    "gusset_thickness": 4.0,
    "base_hole_dia": 3.4,
    "wall_hole_dia": 5.5,
    "corner_chamfer": 4.0,
}


def build(p):
    """Build a parametric 90-degree L-bracket with 45-deg gusset and teardrop holes."""
    w = float(p["width"])
    bl = float(p["base_length"])
    wh = float(p["wall_height"])
    t = float(p["thickness"])
    gt = float(p["gusset_thickness"])
    c = min(float(p["corner_chamfer"]), w * 0.2, bl * 0.2)

    base_pts = [
        (-bl * 0.5, -w * 0.5),
        (bl * 0.5 - c, -w * 0.5),
        (bl * 0.5, -w * 0.5 + c),
        (bl * 0.5, w * 0.5 - c),
        (bl * 0.5 - c, w * 0.5),
        (-bl * 0.5, w * 0.5),
    ]
    base = sketch_extrude("l_bracket", base_pts, t)

    x_hole = bl * 0.2
    y_hole = w * 0.3
    base = hole(base, "+Z", dia=float(p["base_hole_dia"]), pos=(x_hole, y_hole))
    base = hole(base, "+Z", dia=float(p["base_hole_dia"]), pos=(x_hole, -y_hole))

    wall = box("wall", t, w, wh)
    z_off = wh * 0.1
    wall = hole(wall, "+X", dia=float(p["wall_hole_dia"]), pos=(y_hole, z_off), teardrop=True)
    wall = hole(wall, "+X", dia=float(p["wall_hole_dia"]), pos=(-y_hole, z_off), teardrop=True)
    wall = place(wall, x=-bl * 0.5 + t * 0.5)

    wall_inner_x = -bl * 0.5 + t
    leg = min(bl - t - 4.0, wh - t - 4.0)
    x_in = -bl * 0.5 + t * 0.5
    z_in = t * 0.5
    gusset_pts = [
        (x_in, z_in),
        (wall_inner_x + leg, z_in),
        (wall_inner_x + leg, t),
        (wall_inner_x, t + leg),
        (x_in, t + leg),
    ]
    gusset = place(sketch_extrude("gusset", gusset_pts, gt), y=gt * 0.5, rx=90.0)

    bracket = add(base, [wall, gusset], name="l_bracket")
    bracket = chamfer_base(bracket, r=0.4)
    return assemble(bracket, name="l_bracket_assembly")
