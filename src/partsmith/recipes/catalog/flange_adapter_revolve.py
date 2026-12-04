# title: Hose & Pipe Flange Adapter (Revolve)
# tags: flange, adapter, hose, pipe, nozzle, revolve, coupler
# description: Revolved stepped pipe/hose flange adapter with <=45-deg tapers and bolt holes.

from cadkit import assemble, chamfer_base, cut, cylinder, pattern_polar, place, revolve

PARAMS = {
    "flange_od": 58.0,
    "flange_thickness": 4.0,
    "pipe_od": 34.0,
    "hose_od": 24.0,
    "wall_thickness": 3.0,
    "base_height": 14.0,
    "taper_height": 8.0,
    "hose_height": 18.0,
    "bolt_count": 4,
    "bolt_circle_d": 46.0,
    "bolt_hole_d": 4.5,
}


def build(p):
    """Build a revolved stepped pipe-to-hose flange adapter with <=45-deg inner/outer tapers."""
    r_flange = float(p["flange_od"]) * 0.5
    ft = float(p["flange_thickness"])
    r_pipe_out = float(p["pipe_od"]) * 0.5
    r_hose_out = float(p["hose_od"]) * 0.5
    wt = float(p["wall_thickness"])
    r_pipe_in = r_pipe_out - wt
    r_hose_in = r_hose_out - wt

    taper_h = max(float(p["taper_height"]), abs(r_pipe_in - r_hose_in) * 1.15)
    z1 = ft
    z2 = float(p["base_height"])
    z3 = z2 + taper_h
    z4 = z3 + float(p["hose_height"])

    profile = [
        (r_pipe_in, 0.0),
        (r_flange, 0.0),
        (r_flange, z1),
        (r_pipe_out, z1),
        (r_pipe_out, z2),
        (r_hose_out, z3),
        (r_hose_out, z4),
        (r_hose_in, z4),
        (r_hose_in, z3),
        (r_pipe_in, z2),
    ]
    adapter = revolve("flange_adapter", profile, angle=360.0)

    bolt_cutter = place(cylinder("bolt", r=float(p["bolt_hole_d"]) * 0.5, h=ft + 2.0), z=-1.0)
    bolt_holes = pattern_polar(
        bolt_cutter,
        count=int(p["bolt_count"]),
        radius=float(p["bolt_circle_d"]) * 0.5,
    )
    adapter = cut(adapter, bolt_holes, name="flange_adapter")
    adapter = chamfer_base(adapter, r=0.4)
    return assemble(adapter, name="flange_adapter_assembly")
