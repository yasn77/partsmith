# title: Snap-Fit Lid with Chamfered Retaining Tabs
# tags: lid, snap, snap_fit, cover, enclosure, cap
# description: Upside-down snap-fit cover lid with perimeter skirt and 45-deg tapered snap nubs.

from cadkit import (
    add,
    assemble,
    box,
    chamfer_base,
    cut,
    fillet_edges,
    mirror,
    place,
    sketch_extrude,
)

PARAMS = {
    "width": 84.0,
    "depth": 60.0,
    "plate_thickness": 2.4,
    "rim_height": 7.0,
    "rim_thickness": 2.4,
    "wall_inset": 2.7,
    "corner_r": 6.0,
    "tab_length": 18.0,
    "nub_protrusion": 1.4,
}


def build(p):
    """Build an upside-down snap-fit cover lid with <=45-deg chamfered snap nubs."""
    w = float(p["width"])
    d = float(p["depth"])
    pt = float(p["plate_thickness"])
    rim_h = float(p["rim_height"])
    rim_t = float(p["rim_thickness"])
    inset = float(p["wall_inset"])
    corner_r = float(p["corner_r"])
    tab_len = float(p["tab_length"])
    nub = float(p["nub_protrusion"])

    plate = fillet_edges(box("snap_lid", w, d, pt), axis="Z", r=corner_r)

    inner_w = w - 2.0 * inset
    inner_d = d - 2.0 * inset
    skirt_r = max(corner_r - inset, rim_t + 0.6)
    cavity_w = inner_w - 2.0 * rim_t
    cavity_d = inner_d - 2.0 * rim_t
    cavity_r = max(skirt_r - rim_t, 0.5)

    skirt_outer = place(
        fillet_edges(box("so", inner_w, inner_d, rim_h + pt * 0.5), axis="Z", r=skirt_r),
        z=pt * 0.5,
    )
    skirt_inner = place(
        fillet_edges(box("si", cavity_w, cavity_d, rim_h + pt + 2.0), axis="Z", r=cavity_r),
        z=pt - 0.5,
    )
    skirt = cut(skirt_outer, skirt_inner, name="skirt")

    y_outer = inner_d * 0.5
    y_in = y_outer - rim_t * 0.5
    z_start = pt + 1.2
    ramp_h = nub * 1.15
    crest_h = 1.5
    lead_h = nub
    nub_pts = [
        (y_in, z_start),
        (y_outer, z_start),
        (y_outer + nub, z_start + ramp_h),
        (y_outer + nub, z_start + ramp_h + crest_h),
        (y_outer, z_start + ramp_h + crest_h + lead_h),
        (y_in, z_start + ramp_h + crest_h + lead_h),
    ]
    tab_raw = sketch_extrude("tab", nub_pts, tab_len)
    tab_pos_y = place(place(tab_raw, y=tab_len * 0.5, rx=90.0), rz=90.0)
    tab_neg_y = mirror(tab_pos_y, plane="XZ", name="tab_neg_y")

    lid = add(plate, [skirt, tab_pos_y, tab_neg_y], name="snap_lid")
    lid = chamfer_base(lid, r=0.4)
    return assemble(lid, name="snap_fit_lid_assembly")
