"""Unit tests for the headless 2x2 color-coded contact sheet renderer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import partsmith.cadkit as ck
from partsmith.render import render_contact_sheet


def test_render_contact_sheet_produces_valid_annotated_png(tmp_path: Path) -> None:
    base = ck.box("base_plate", 50, 30, 4)
    boss = ck.place(ck.heatset_boss("mount_boss", m_size="M3", h=8), x=10, z=4)
    asm = ck.assemble(base, boss)

    part_meshes = {p.name: p.to_trimesh() for p in asm.parts}
    out_png = tmp_path / "preview_4view.png"
    res = render_contact_sheet(part_meshes, asm.part_colors(), out_png)

    assert res.is_file()
    with Image.open(res) as img:
        assert img.format == "PNG"
        assert img.size == (1280, 1040)
        arr = np.asarray(img)
        # Ensure image is non-blank and has rich color variance across rendered parts
        assert float(arr.std()) > 15.0
