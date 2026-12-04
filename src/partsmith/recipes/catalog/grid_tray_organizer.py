# title: Modular Grid Tray Organizer
# tags: tray, grid, organizer, bin, desk, divider, storage
# description: Rounded compartment organizer tray with shelled walls and internal grid dividers.

from cadkit import add, assemble, box, chamfer_base, fillet_edges, intersect, place, shell

PARAMS = {
    "width": 120.0,
    "depth": 84.0,
    "height": 26.0,
    "wall": 2.4,
    "divider_thickness": 2.0,
    "corner_r": 6.0,
    "cols": 3,
    "rows": 2,
}


def build(p):
    """Build a multi-compartment grid organizer tray with rounded walls and internal dividers."""
    w = float(p["width"])
    d = float(p["depth"])
    h = float(p["height"])
    wall = float(p["wall"])
    div_t = float(p["divider_thickness"])
    corner_r = float(p["corner_r"])
    cols = max(1, int(p["cols"]))
    rows = max(1, int(p["rows"]))

    outer = fillet_edges(box("grid_tray", w, d, h), axis="Z", r=corner_r)
    tray = shell(outer, open_faces="+Z", thickness=wall)

    inner_w = w - 2.0 * wall
    inner_d = d - 2.0 * wall
    div_h = h - wall * 0.5

    raw_dividers = []
    for i in range(1, cols):
        x_pos = -inner_w * 0.5 + i * (inner_w / cols)
        raw_dividers.append(place(box(f"xdiv_{i}", div_t, d + 2.0, div_h), x=x_pos, z=wall * 0.5))
    for j in range(1, rows):
        y_pos = -inner_d * 0.5 + j * (inner_d / rows)
        raw_dividers.append(place(box(f"ydiv_{j}", w + 2.0, div_t, div_h), y=y_pos, z=wall * 0.5))

    if raw_dividers:
        div_union = (
            raw_dividers[0]
            if len(raw_dividers) == 1
            else add(raw_dividers[0], raw_dividers[1:], name="dividers")
        )
        inner_clip = place(
            fillet_edges(
                box("clip", w - wall, d - wall, h + 2.0),
                axis="Z",
                r=max(corner_r - wall * 0.5, 1.0),
            ),
            z=-1.0,
        )
        dividers = intersect(div_union, inner_clip, name="dividers")
        tray = add(tray, dividers, name="grid_tray")

    tray = chamfer_base(tray, r=0.4)
    return assemble(tray, name="grid_tray_assembly")
