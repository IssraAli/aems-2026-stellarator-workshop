"""Builds a minimal VMEC input file from a SurfaceBSpline, without needing
the compiled VMEC/MPI extension that simsopt.mhd.Vmec requires.

SurfaceRZFourier.get_nml() already emits a complete "&INDATA ... RBC/ZBS
... /" block in pure Python. We only need to add MPOL/NTOR/PHIEDGE -- DESC's
VMEC input parser (desc.input_reader.InputReader) defaults pressure and
current profiles to zero when absent, which is exactly the vacuum solve we
want: rotational transform emerges purely from the boundary shape.
"""

import tempfile


def build_vmec_input_text(surf, mpol: int | None = None, ntor: int | None = None, phiedge: float = 1.0) -> str:
    rz = surf.to_RZFourier(M=mpol, N=ntor)
    nml = rz.get_nml()

    lines = nml.splitlines()
    insert_at = next(i for i, l in enumerate(lines) if l.startswith("NFP")) + 1
    lines[insert_at:insert_at] = [
        f"MPOL = {rz.mpol + 1}",
        f"NTOR = {rz.ntor}",
        f"PHIEDGE = {phiedge}",
        # NCURR=1 + AC=0 selects a current-profile (not iota-profile) solve
        # with zero net toroidal current at every surface -- a true vacuum
        # equilibrium where rotational transform emerges from the boundary
        # shape alone. Omitting NCURR entirely defaults to an iota-profile
        # solve with AI=0, which would instead *prescribe* iota=0
        # everywhere -- the opposite of what we want.
        "NCURR = 1",
        "AC = 0",
    ]
    return "\n".join(lines) + "\n"


def write_vmec_input_tempfile(surf, **kwargs) -> str:
    """Writes the input text to a temp file and returns its path.

    desc.input_reader.InputReader wants a real filename, not a string, so
    this is the entry point desc_solve.py uses.
    """
    text = build_vmec_input_text(surf, **kwargs)
    f = tempfile.NamedTemporaryFile(mode="w", prefix="input.aems_", suffix="", delete=False)
    f.write(text)
    f.close()
    return f.name
