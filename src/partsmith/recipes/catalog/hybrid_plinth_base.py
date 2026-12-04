# title: Hybrid Parametric Plinth Base with Magnet Pocket & Alignment Pin
# tags: hybrid, plinth, base, pedestal, magnet, mesh, import_mesh, mesh_boolean
# description: Stepped plinth with magnet pocket and alignment pin for import_mesh + mesh_boolean.

from cadkit import assemble, chamfer_base, chamfer_edges, cylinder, hole, place, revolve

PARAMS = {
    "base_radius": 34.0,
    "top_radius": 26.0,
    "step_height": 6.0,
    "taper_height": 8.0,
    "upper_height": 4.0,
    "magnet_dia": 10.2,
    "magnet_depth": 3.2,
    "pin_dia": 5.0,
    "pin_height": 6.0,
    "pin_offset_x": 14.0,
    "chamfer_r": 0.6,
}


def build(p):
    """Build a stepped display plinth with top magnet pocket and alignment pin/recess."""
    base_r = float(p["base_radius"])
    top_r = float(p["top_radius"])
    step_h = float(p["step_height"])
    taper_h = float(p["taper_height"])
    upper_h = float(p["upper_height"])
    total_h = step_h + taper_h + upper_h

    profile = [
        (0.0, 0.0),
        (base_r, 0.0),
        (base_r, step_h),
        (top_r, step_h + taper_h),
        (top_r, total_h),
        (0.0, total_h),
    ]
    plinth = revolve("plinth_base", profile, angle=360.0)
    plinth = hole(
        plinth,
        "+Z",
        dia=float(p["magnet_dia"]),
        depth=float(p["magnet_depth"]),
        pos=(0.0, 0.0),
    )
    plinth = hole(
        plinth,
        "+Z",
        dia=float(p["pin_dia"]) + 0.4,
        depth=3.0,
        pos=(-float(p["pin_offset_x"]), 0.0),
    )
    plinth = chamfer_base(plinth, r=float(p["chamfer_r"]))

    pin = cylinder("alignment_pin", r=float(p["pin_dia"]) * 0.5, h=float(p["pin_height"]))
    pin = chamfer_edges(pin, selector="top", r=0.6)
    pin = place(pin, x=float(p["pin_offset_x"]), z=total_h)

    # Hybrid organic mesh integration pattern (uncomment when an exported mesh asset exists):
    # from cadkit import add, import_mesh, mesh_boolean
    # sculpt = import_mesh("sculpt_top", "assets/sculpt.glb", target_height_mm=55.0, up_axis="Y")
    # sculpt = place(sculpt, z=total_h - 0.5)
    # combined = mesh_boolean(plinth, sculpt, op="union", name="hybrid_plinth_sculpt")
    # return assemble(combined, name="hybrid_plinth_assembly")

    return assemble(plinth, pin, name="hybrid_plinth_assembly")
