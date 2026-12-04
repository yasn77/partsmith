# title: Vertical Wall Mount Cradle with Teardrop Keyholes
# tags: wall_mount, mount, teardrop, cradle, hook, vertical
# description: Upright wall cradle with teardrop screw holes, front lip, and 45-deg side ribs.

from cadkit import add, assemble, box, chamfer_base, hole, mirror, place, sketch_extrude

PARAMS = {
    "width": 64.0,
    "back_height": 48.0,
    "shelf_depth": 26.0,
    "lip_height": 14.0,
    "wall_thickness": 4.5,
    "rib_thickness": 4.0,
    "hole_dia": 5.0,
    "hole_spacing": 36.0,
}


def build(p):
    """Build a support-free upright wall mount cradle with horizontal teardrop holes."""
    w = float(p["width"])
    back_h = float(p["back_height"])
    shelf_d = float(p["shelf_depth"])
    lip_h = float(p["lip_height"])
    t = float(p["wall_thickness"])
    rib_t = float(p["rib_thickness"])
    hole_dia = float(p["hole_dia"])
    spacing = float(p["hole_spacing"])

    back = box("wall_mount", w, t, back_h)
    z_off = back_h * 0.5 - 14.0
    back = hole(back, "+Y", dia=hole_dia, pos=(-spacing * 0.5, z_off), teardrop=True)
    back = hole(back, "+Y", dia=hole_dia, pos=(spacing * 0.5, z_off), teardrop=True)
    back = place(back, y=-t * 0.5)

    floor = place(box("floor", w, shelf_d, t), y=-shelf_d * 0.5)
    lip = place(box("lip", w, t, lip_h), y=-shelf_d + t * 0.5)

    leg = min(shelf_d - 2.0 * t - 2.0, back_h - t - 4.0)
    y_in = -t * 0.5
    y_wall = -t
    z_in = t * 0.5
    rib_pts = [
        (y_in, z_in),
        (y_wall - leg, z_in),
        (y_wall - leg, t),
        (y_wall, t + leg),
        (y_in, t + leg),
    ]
    rib_raw = sketch_extrude("rib", rib_pts, rib_t)
    rib_yz = place(place(rib_raw, y=rib_t * 0.5, rx=90.0), rz=90.0)
    left_rib = place(rib_yz, x=-w * 0.5 + rib_t * 0.5)
    right_rib = mirror(left_rib, plane="YZ", name="right_rib")

    mount = add(back, [floor, lip, left_rib, right_rib], name="wall_mount")
    mount = chamfer_base(mount, r=0.4)
    return assemble(mount, name="wall_mount_assembly")
