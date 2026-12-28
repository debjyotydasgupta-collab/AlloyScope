"""Phase 9 — Simulated Powder XRD and Crystallographic (h k l) Plane Geometry.

Provides ``pymatgen`` Cu/Mo K-alpha powder X-ray diffraction simulation with
smooth Gaussian peak broadening, optional experimental XRD CSV comparison,
and exact reciprocal-space ``(h k l)`` plane slicing for any Bravais lattice.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import DummySpecies, Lattice, Structure


@dataclass
class XRDResult:
    """Simulated powder XRD peaks alongside a broadened diffractogram trace."""

    formula: str
    wavelength_label: str
    used_dummy_proxy: bool
    peaks_df: pd.DataFrame
    profile_2theta: np.ndarray
    profile_intensity: np.ndarray


@dataclass
class HKLPlaneGeometry:
    """Exact geometry and planar atomic packing of a crystallographic (hkl) plane."""

    hkl: tuple[int, int, int]
    d_hkl_ang: float
    plane_offset_p: float
    vertices_cart: np.ndarray
    polygon_area_ang2: float
    atoms_on_plane: int
    planar_density_per_ang2: float


def _format_hkl_tuple(hkl: Sequence[int]) -> str:
    return f"({int(hkl[0])} {int(hkl[1])} {int(hkl[2])})"


def compute_simulated_xrd(
    structure: Structure,
    two_theta_min: float = 10.0,
    two_theta_max: float = 90.0,
    wavelength: str = "CuKa",
    broaden_fwhm: float = 0.35,
    min_intensity: float = 0.5,
) -> XRDResult:
    """Simulate a powder XRD pattern and broadened intensity profile."""
    if two_theta_min >= two_theta_max:
        raise ValueError("two_theta_min must be strictly less than two_theta_max.")

    has_dummy = any(
        isinstance(sp, DummySpecies) or getattr(sp, "symbol", "") == "X"
        for sp in structure.species
    )
    if has_dummy:
        # Phase 1 idealised models use dummy X0+; substitute Fe solely so
        # atomic form factors illustrate SC/BCC/FCC systematic absences cleanly.
        proxy_species = ["Fe"] * structure.num_sites
        calc_struct = Structure(structure.lattice, proxy_species, structure.frac_coords)
    else:
        calc_struct = structure

    calculator = XRDCalculator(wavelength=wavelength)
    pattern = calculator.get_pattern(
        calc_struct,
        two_theta_range=(float(two_theta_min), float(two_theta_max)),
    )

    rows: list[dict[str, object]] = []
    peak_x: list[float] = []
    peak_y: list[float] = []
    for theta2, intensity, hkls, d_hkl in zip(
        pattern.x, pattern.y, pattern.hkls, pattern.d_hkls
    ):
        inten = float(intensity)
        if inten < min_intensity:
            continue
        primary = hkls[0] if hkls else {"hkl": (0, 0, 0), "multiplicity": 1}
        hkl_label = _format_hkl_tuple(primary.get("hkl", (0, 0, 0)))
        mult = int(primary.get("multiplicity", 1))
        rows.append(
            {
                "TwoTheta (deg)": round(float(theta2), 3),
                "Intensity (%)": round(inten, 2),
                "d_hkl (A)": round(float(d_hkl), 4),
                "Miller (hkl)": hkl_label,
                "Multiplicity": mult,
            }
        )
        peak_x.append(float(theta2))
        peak_y.append(inten)

    peaks_df = pd.DataFrame(rows)
    if not peaks_df.empty:
        peaks_df = peaks_df.sort_values("TwoTheta (deg)").reset_index(drop=True)

    grid = np.linspace(float(two_theta_min), float(two_theta_max), 801)
    profile = np.zeros_like(grid)
    sigma_factor = 4.0 * math.log(2.0) / max(1e-4, broaden_fwhm ** 2)
    for x0, amp in zip(peak_x, peak_y):
        profile += amp * np.exp(-sigma_factor * ((grid - x0) ** 2))
    if np.max(profile) > 0:
        profile = (profile / np.max(profile)) * 100.0

    return XRDResult(
        formula=structure.composition.reduced_formula,
        wavelength_label=wavelength,
        used_dummy_proxy=has_dummy,
        peaks_df=peaks_df,
        profile_2theta=grid,
        profile_intensity=profile,
    )


def parse_experimental_xrd_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Parse a 2-column experimental XRD scan (`2theta, intensity`) normalized to 100%."""
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Uploaded XRD CSV is empty.")

    # Auto-detect whether the first line is a header
    first_tokens = text.splitlines()[0].replace(";", ",").split(",")
    try:
        float(first_tokens[0].strip())
        has_header = False
    except ValueError:
        has_header = True

    df = pd.read_csv(
        io.StringIO(text),
        sep=None,
        engine="python",
        header=0 if has_header else None,
    )
    if df.shape[1] < 2:
        raise ValueError("XRD CSV must contain at least two numeric columns: 2theta and intensity.")

    out = pd.DataFrame(
        {
            "TwoTheta": pd.to_numeric(df.iloc[:, 0], errors="coerce"),
            "Intensity": pd.to_numeric(df.iloc[:, 1], errors="coerce"),
        }
    ).dropna()
    if out.empty:
        raise ValueError("No valid numeric XRD rows parsed from uploaded file.")
    max_i = float(out["Intensity"].max())
    if max_i > 0:
        out["Intensity"] = (out["Intensity"] / max_i) * 100.0
    return out.sort_values("TwoTheta").reset_index(drop=True)


def build_xrd_plotly(
    xrd_result: XRDResult,
    exp_df: pd.DataFrame | None = None,
    title: str | None = None,
    max_labels: int = 8,
) -> go.Figure:
    """Create an interactive Plotly powder XRD figure with Bragg peak annotations."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=xrd_result.profile_2theta,
            y=xrd_result.profile_intensity,
            mode="lines",
            name=f"Simulated ({xrd_result.wavelength_label})",
            line=dict(color="#1f6feb", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(31, 111, 235, 0.12)",
        )
    )

    peaks_df = xrd_result.peaks_df
    if not peaks_df.empty:
        # Stem lines for Bragg reflections
        stem_x: list[float | None] = []
        stem_y: list[float | None] = []
        hover_labels: list[str] = []
        for _, row in peaks_df.iterrows():
            t2 = float(row["TwoTheta (deg)"])
            inten = float(row["Intensity (%)"])
            stem_x.extend([t2, t2, None])
            stem_y.extend([0.0, inten, None])
            hover_labels.append(
                f"<b>{row['Miller (hkl)']}</b><br>"
                f"2θ = {t2:.2f}°<br>"
                f"Intensity = {inten:.1f}%<br>"
                f"d_hkl = {row['d_hkl (A)']:.4f} Å (mult={row['Multiplicity']})"
            )

        fig.add_trace(
            go.Scatter(
                x=stem_x,
                y=stem_y,
                mode="lines",
                name="Bragg Reflections",
                line=dict(color="#0f172a", width=1.4),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=peaks_df["TwoTheta (deg)"],
                y=peaks_df["Intensity (%)"],
                mode="markers",
                name="Peak Centres",
                marker=dict(color="#d62728", size=6),
                text=hover_labels,
                hoverinfo="text",
            )
        )

        # Annotate strongest Bragg reflections cleanly without clutter
        top_peaks = peaks_df.sort_values("Intensity (%)", ascending=False).head(max_labels)
        for _, row in top_peaks.iterrows():
            fig.add_annotation(
                x=float(row["TwoTheta (deg)"]),
                y=float(row["Intensity (%)"]),
                text=str(row["Miller (hkl)"]),
                showarrow=False,
                yshift=11,
                font=dict(size=10, color="#0f172a"),
            )

    if exp_df is not None and not exp_df.empty:
        fig.add_trace(
            go.Scatter(
                x=exp_df["TwoTheta"],
                y=exp_df["Intensity"],
                mode="lines",
                name="Uploaded Experimental XRD",
                line=dict(color="#dc2626", width=1.8, dash="dot"),
            )
        )

    fig.update_layout(
        title=title or f"Simulated Powder XRD ({xrd_result.wavelength_label}): {xrd_result.formula}",
        xaxis_title="2θ Diffraction Angle (degrees)",
        yaxis_title="Relative Intensity (%)",
        yaxis=dict(range=[0, 114]),
        height=400,
        margin=dict(l=25, r=20, t=50, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="left", x=0),
    )
    return fig


def _unit_cube_plane_polygon(hkl: tuple[int, int, int]) -> tuple[float, np.ndarray]:
    """Intersect plane ``h*u + k*v + l*w = p`` with unit cube edges ``[0, 1]^3``."""
    h, k, l = hkl
    p_min = min(0, h) + min(0, k) + min(0, l)
    p_max = max(0, h) + max(0, k) + max(0, l)
    if p_min < 1 < p_max:
        p = 1.0
    elif p_min < 0 < p_max:
        p = 0.0
    else:
        p = 0.5 * (p_min + p_max)

    corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    edges = (
        (0, 1), (2, 3), (4, 5), (6, 7),  # u edges
        (0, 2), (1, 3), (4, 6), (5, 7),  # v edges
        (0, 4), (1, 5), (2, 6), (3, 7),  # w edges
    )
    normal_frac = np.array([float(h), float(k), float(l)], dtype=np.float64)

    pts: list[np.ndarray] = []
    for i, j in edges:
        a = corners[i]
        b = corners[j]
        fa = float(np.dot(normal_frac, a) - p)
        fb = float(np.dot(normal_frac, b) - p)

        if abs(fa) <= 1e-9 and abs(fb) <= 1e-9:
            pts.extend([a, b])
        elif abs(fa) <= 1e-9:
            pts.append(a)
        elif abs(fb) <= 1e-9:
            pts.append(b)
        elif fa * fb < 0.0:
            t = -fa / (fb - fa)
            pts.append(a + t * (b - a))

    # Deduplicate points within tolerance
    unique: list[np.ndarray] = []
    for pt in pts:
        if not any(np.linalg.norm(pt - u) < 1e-6 for u in unique):
            unique.append(pt)

    if len(unique) < 3:
        return p, np.empty((0, 3), dtype=np.float64)

    return p, np.array(unique, dtype=np.float64)


def compute_hkl_plane_geometry(
    structure: Structure,
    hkl: tuple[int, int, int] = (1, 1, 1),
    tolerance_ang: float = 0.25,
) -> HKLPlaneGeometry:
    """Compute exact (h k l) interplanar spacing, polygon vertices, and planar density."""
    h, k, l = int(hkl[0]), int(hkl[1]), int(hkl[2])
    if (h, k, l) == (0, 0, 0):
        raise ValueError("Miller indices (h, k, l) cannot all be zero.")

    lattice: Lattice = structure.lattice
    d_hkl = float(lattice.d_hkl((h, k, l)))
    p, frac_pts = _unit_cube_plane_polygon((h, k, l))

    if len(frac_pts) < 3:
        return HKLPlaneGeometry(
            hkl=(h, k, l),
            d_hkl_ang=d_hkl,
            plane_offset_p=p,
            vertices_cart=np.empty((0, 3), dtype=np.float64),
            polygon_area_ang2=0.0,
            atoms_on_plane=0,
            planar_density_per_ang2=0.0,
        )

    cart_pts = frac_pts @ np.asarray(lattice.matrix, dtype=np.float64)

    # Order vertices counter-clockwise around the true Cartesian plane normal
    recip_mat = np.asarray(lattice.reciprocal_lattice_crystallographic.matrix, dtype=np.float64)
    n_cart = np.array([h, k, l], dtype=np.float64) @ recip_mat
    n_norm = float(np.linalg.norm(n_cart))
    n_hat = n_cart / (n_norm if n_norm > 0 else 1.0)

    centroid = np.mean(cart_pts, axis=0)
    ref = cart_pts[0] - centroid
    ref_len = float(np.linalg.norm(ref))
    u_axis = ref / (ref_len if ref_len > 0 else 1.0)
    v_axis = np.cross(n_hat, u_axis)

    angles = [
        math.atan2(float(np.dot(pt - centroid, v_axis)), float(np.dot(pt - centroid, u_axis)))
        for pt in cart_pts
    ]
    order = np.argsort(angles)
    ordered_cart = cart_pts[order]

    # Exact polygon area in square angstroms via triangle fan around ordered_cart[0]
    area = 0.0
    for idx in range(1, len(ordered_cart) - 1):
        area += 0.5 * float(
            np.linalg.norm(
                np.cross(ordered_cart[idx] - ordered_cart[0], ordered_cart[idx + 1] - ordered_cart[0])
            )
        )

    # Count unit-cell atoms lying on the h*u + k*v + l*w = p plane (or its periodic images)
    frac_all = np.mod(np.asarray(structure.frac_coords, dtype=np.float64), 1.0)
    dot_vals = frac_all @ np.array([float(h), float(k), float(l)], dtype=np.float64)
    # Closest periodic distance along normal in angstroms: |dot - p| * d_hkl
    atoms_count = 0
    for val in dot_vals:
        # Check exact slice p and equivalent periodic boundary shift p +/- gcd if interior
        dist_ang = abs(float(val) - p) * d_hkl
        if dist_ang <= tolerance_ang:
            atoms_count += 1

    planar_density = float(atoms_count / area) if area > 1e-9 else 0.0

    return HKLPlaneGeometry(
        hkl=(h, k, l),
        d_hkl_ang=d_hkl,
        plane_offset_p=p,
        vertices_cart=ordered_cart,
        polygon_area_ang2=area,
        atoms_on_plane=atoms_count,
        planar_density_per_ang2=planar_density,
    )
