# title: Upright Cable Clip & Retaining Clamp
# tags: cable, clip, clamp, holder, organizer, mount
# description: Upright C-channel cable clip with dual mounting ears and teardrop screw holes.

from cadkit import add, assemble, box, chamfer_base, cut, cylinder, hole, place, sketch_extrude

PARAMS = {
    "cable_dia": 10.0,
    "wall_thickness": 2.8,
    "clip_width": 16.0,
    "jaw_opening": 7.2,
    "tab_length": 14.0,
    "screw_dia": 3.4,
}


def build(p):
    """Build a support-free upright C-clip cable clamp with dual screw tabs."""
    cable_d = float(p["cable_dia"])
    wall = float(p["wall_thickness"])
    clip_w = float(p["clip_width"])
    opening = float(p["jaw_opening"])
    tab_len = float(p["tab_length"])
    screw_d = float(p["screw_dia"])

    inner_r = cable_d * 0.5
    outer_r = inner_r + wall

    ring_outer = cylinder("cable_clip", r=outer_r, h=clip_w)
    saddle = sketch_extrude(
        "saddle",
        [
            (-outer_r, -outer_r),
            (0.0, -outer_r),
            (0.0, outer_r),
            (-outer_r, outer_r),
        ],
        clip_w,
    )
    flange = box("flange", wall, 2.0 * (outer_r + tab_len), clip_w)
    flange = hole(flange, "+X", dia=screw_d, pos=(outer_r + tab_len * 0.5, 0.0), teardrop=True)
    flange = hole(flange, "+X", dia=screw_d, pos=(-(outer_r + tab_len * 0.5), 0.0), teardrop=True)
    flange = place(flange, x=-outer_r + wall * 0.5)

    body = add(ring_outer, [saddle, flange], name="cable_clip")
    bore = place(cylinder("bore", r=inner_r, h=clip_w + 2.0), z=-1.0)
    slot = place(
        box("slot", outer_r + 4.0, opening, clip_w + 2.0),
        x=(outer_r + 4.0) * 0.5,
        z=-1.0,
    )

    clip = cut(body, [bore, slot], name="cable_clip")
    clip = chamfer_base(clip, r=0.4)
    return assemble(clip, name="cable_clip_assembly")
