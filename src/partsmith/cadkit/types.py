"""Core types, palette, and exceptions for the cadkit micro-DSL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import trimesh

PART_PALETTE: tuple[str, ...] = (
    "#2563EB",  # blue
    "#DC2626",  # red
    "#16A34A",  # green
    "#D97706",  # amber
    "#7C3AED",  # violet
    "#0891B2",  # cyan
    "#DB2777",  # pink
    "#65A30D",  # lime
)


class CadKitError(Exception):
    """Raised when a cadkit geometry operation, naming rule, or export fails."""


def validate_part_name(name: str) -> str:
    """Validate and normalize a part name for shared .label / .3mf / legend tracking."""
    if not isinstance(name, str) or not name.strip():
        raise CadKitError("Part name must be a non-empty string.")
    cleaned = name.strip()
    if any(ch in cleaned for ch in ("/", "\\", "\0")):
        raise CadKitError(f"Part name {cleaned!r} contains invalid path characters.")
    return cleaned


@dataclass
class CadPart:
    """Named 3D solid backed by either a build123d B-Rep shape or a trimesh mesh."""

    name: str
    _shape: Any | None = None
    _mesh: trimesh.Trimesh | None = None
    _mesh_cache: dict[tuple[float, float], trimesh.Trimesh] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self.name = validate_part_name(self.name)
        if (self._shape is None) == (self._mesh is None):
            raise CadKitError(f"CadPart {self.name!r} must have exactly one of _shape or _mesh.")
        if self._shape is not None:
            self._shape.label = self.name

    @property
    def label(self) -> str:
        """Return the canonical part label."""
        return self.name

    @property
    def kind(self) -> Literal["brep", "mesh"]:
        """Return backing geometry representation."""
        return "brep" if self._shape is not None else "mesh"

    @property
    def shape(self) -> Any:
        """Return underlying build123d B-Rep shape, raising if mesh-backed."""
        if self._shape is None:
            raise CadKitError(f"Part {self.name!r} is mesh-backed and does not have a B-Rep shape.")
        return self._shape

    @property
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Return ((min_x, min_y, min_z), (max_x, max_y, max_z)) in millimeters."""
        if self._shape is not None:
            bb = self._shape.bounding_box()
            return (
                (float(bb.min.X), float(bb.min.Y), float(bb.min.Z)),
                (float(bb.max.X), float(bb.max.Y), float(bb.max.Z)),
            )
        assert self._mesh is not None
        b = self._mesh.bounds
        return (
            (float(b[0][0]), float(b[0][1]), float(b[0][2])),
            (float(b[1][0]), float(b[1][1]), float(b[1][2])),
        )

    @property
    def size(self) -> tuple[float, float, float]:
        """Return (size_x, size_y, size_z) dimensions in millimeters."""
        bmin, bmax = self.bounds
        return (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])

    @property
    def center(self) -> tuple[float, float, float]:
        """Return bounding-box center (cx, cy, cz) in millimeters."""
        bmin, bmax = self.bounds
        return (
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        )

    @property
    def volume(self) -> float:
        """Return solid volume in cubic millimeters."""
        if self._shape is not None:
            return float(abs(self._shape.volume))
        assert self._mesh is not None
        return float(abs(self._mesh.volume))

    def with_name(self, name: str) -> CadPart:
        """Return a shallow wrapper copy with an updated part name."""
        if self._shape is not None:
            return CadPart(name=name, _shape=self._shape)
        assert self._mesh is not None
        return CadPart(name=name, _mesh=self._mesh.copy())

    def to_trimesh(
        self, tolerance: float = 0.05, angular_tolerance: float = 0.1
    ) -> trimesh.Trimesh:
        """Return a watertight copy of the part as a trimesh.Trimesh."""
        if self._mesh is not None:
            return self._mesh.copy()

        key = (float(tolerance), float(angular_tolerance))
        if key not in self._mesh_cache:
            from partsmith.cadkit.mesh_bridge import shape_to_trimesh

            self._mesh_cache[key] = shape_to_trimesh(
                self._shape,
                tolerance=tolerance,
                angular_tolerance=angular_tolerance,
            )
        return self._mesh_cache[key].copy()


@dataclass
class CadAssembly:
    """Validated collection of uniquely named CadPart components."""

    name: str
    parts: list[CadPart]

    def __post_init__(self) -> None:
        self.name = validate_part_name(self.name)
        if not self.parts:
            raise CadKitError("Assembly must contain at least one part.")
        seen: set[str] = set()
        for part in self.parts:
            if not isinstance(part, CadPart):
                raise CadKitError(f"Expected CadPart in assembly, got {type(part).__name__}.")
            if part.name in seen:
                raise CadKitError(
                    f"Duplicate part name {part.name!r} in assembly {self.name!r}. "
                    "Every part must have a unique name."
                )
            seen.add(part.name)

    def part_colors(self) -> dict[str, str]:
        """Return deterministic hex color mapping for every named part."""
        return {
            part.name: PART_PALETTE[idx % len(PART_PALETTE)] for idx, part in enumerate(self.parts)
        }

    def has_only_brep(self) -> bool:
        """Return True if all parts have underlying B-Rep shapes."""
        return all(part.kind == "brep" for part in self.parts)
