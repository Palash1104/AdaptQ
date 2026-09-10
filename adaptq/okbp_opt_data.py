"""
OpenKBP-Opt data access for AdaptQ.

CORRECTED against the real dataset (pt_241 inspection):

1. The dose influence matrix is dij.npz -- a scipy sparse COO matrix,
   NOT a CSV. Shape (2,097,152 voxels x 10,580 beamlets) with ~37.6M
   nonzeros. The previous CSV parser was wrong and is removed.

2. Cast to float32 on load. The file stores float64, which costs
   ~600 MB per patient in RAM for no accuracy benefit here.

3. Cache is now LRU-capped. Keeping 100 patients resident would need
   30+ GB. Default keeps 2.

4. Beamlets are grouped BY REAL BEAM using beamlet_indices.csv.
   pt_241 has 9 beams over 10,580 beamlets, so the natural action
   space is 9 -- one scalar per beam angle. That is both smaller and
   more clinically meaningful than arbitrary contiguous chunks.

5. Not every structure exists for every patient (pt_241 has no
   Esophagus, Larynx or Mandible). Missing structures map to None and
   are skipped by the objective.
"""

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


# ==========================================================
# Constants
# ==========================================================

TARGET_NAMES = ["PTV56", "PTV63", "PTV70"]

OAR_NAMES = [
    "Brainstem",
    "SpinalCord",
    "RightParotid",
    "LeftParotid",
    "Esophagus",
    "Larynx",
    "Mandible",
]

ALL_STRUCTURES = TARGET_NAMES + OAR_NAMES

TARGET_PRESCRIPTIONS = {"PTV56": 56.0, "PTV63": 63.0, "PTV70": 70.0}

OAR_LIMITS = {
    "Brainstem": 54.0,
    "SpinalCord": 45.0,
    "RightParotid": 26.0,
    "LeftParotid": 26.0,
    "Esophagus": 34.0,
    "Larynx": 40.0,
    "Mandible": 70.0,
}

VOLUME_SHAPE = (128, 128, 128)
N_VOXELS = int(np.prod(VOLUME_SHAPE))   # 2,097,152

DOSE_SCALE = 80.0

# Structures with fewer voxels than this give unreliable statistics.
# pt_241's LeftParotid has only 89 voxels -- flagged, not dropped.
SMALL_STRUCTURE_WARN = 150


# ==========================================================
# Sparse CSV helpers
# ==========================================================

def _read_sparse_vector(path, n=N_VOXELS, binary=False):
    """
    Read an OpenKBP sparse CSV into a dense flat vector.

    Format is an unnamed index column plus an optional 'data' column.
    Structure masks have indices only; ct/dose have values.
    """

    path = Path(path)

    if not path.exists():
        return None

    df = pd.read_csv(path, index_col=0)

    out = np.zeros(n, dtype=np.float32)
    indices = df.index.to_numpy().astype(np.int64)

    if binary or "data" not in df.columns:
        out[indices] = 1.0
    else:
        out[indices] = df["data"].to_numpy().astype(np.float32)

    return out


# ==========================================================
# Dose influence matrix
# ==========================================================

def load_dose_influence_matrix(patient_dir, dtype=np.float32):
    """
    Load dij.npz as a CSR matrix of shape (n_voxels, n_beamlets),
    so that dose_flat = D @ w.

    Stored as scipy COO in npz form. We rebuild explicitly rather than
    using sparse.load_npz so the dtype cast happens before the CSR
    conversion allocates.
    """

    patient_dir = Path(patient_dir)
    path = patient_dir / "dij.npz"

    if not path.exists():
        raise FileNotFoundError(
            f"dij.npz not found in {patient_dir}. "
            f"Files present: {sorted(p.name for p in patient_dir.iterdir())}"
        )

    with np.load(path, allow_pickle=False) as z:

        fmt = z["format"]
        fmt = fmt.item() if hasattr(fmt, "item") else fmt

        if isinstance(fmt, bytes):
            fmt = fmt.decode()

        if str(fmt).lower() != "coo":
            raise ValueError(
                f"Expected COO format in {path}, found {fmt!r}. "
                f"Use scipy.sparse.load_npz instead."
            )

        shape = tuple(int(x) for x in z["shape"])
        row = z["row"].astype(np.int32, copy=False)
        col = z["col"].astype(np.int32, copy=False)
        data = z["data"].astype(dtype, copy=False)

    coo = sparse.coo_matrix((data, (row, col)), shape=shape, dtype=dtype)

    return coo.tocsr()


# ==========================================================
# Beam grouping
# ==========================================================

def load_beam_groups(patient_dir, n_beamlets, subdivisions=1):
    """
    Group beamlets by their real beam angle, using beamlet_indices.csv.

    pt_241 has 9 beams over 10,580 beamlets, so the default action
    space is 9: one weight multiplier per beam angle. Each action then
    means something a physicist recognises -- "reduce the beam entering
    at angle 3 by 3 percent".

    subdivisions > 1 splits each beam into that many contiguous
    sub-groups, giving finer control at the cost of a larger action
    space (9 beams x 2 = 18 actions, and so on).

    Falls back to contiguous chunks if the file is unreadable.
    """

    patient_dir = Path(patient_dir)
    path = patient_dir / "beamlet_indices.csv"

    beam_of = None

    if path.exists():

        df = pd.read_csv(path)

        # Find whichever column holds the beam identifier.
        candidates = [
            c for c in df.columns
            if any(k in c.lower() for k in ("beam", "angle", "gantry"))
            and "index" not in c.lower()
        ]

        if not candidates:
            # Fall back to any low-cardinality integer column.
            candidates = [
                c for c in df.columns
                if df[c].dtype.kind in "iu" and df[c].nunique() <= 64
            ]

        if candidates and len(df) == n_beamlets:
            beam_of = df[candidates[0]].to_numpy()

    if beam_of is None:
        # No usable beam labels -- contiguous fallback.
        n_groups = 9 * subdivisions
        edges = np.linspace(0, n_beamlets, n_groups + 1).astype(int)
        return [
            np.arange(edges[i], edges[i + 1])
            for i in range(n_groups)
            if edges[i + 1] > edges[i]
        ]

    groups = []

    for beam in np.unique(beam_of):

        idx = np.flatnonzero(beam_of == beam)

        if subdivisions <= 1:
            groups.append(idx)
            continue

        edges = np.linspace(0, len(idx), subdivisions + 1).astype(int)

        for s in range(subdivisions):
            if edges[s + 1] > edges[s]:
                groups.append(idx[edges[s]:edges[s + 1]])

    return groups


# ==========================================================
# Fluence fitting (no Gurobi required)
# ==========================================================

def fit_fluence(
    D,
    target_dose,
    weight_mask=None,
    iterations=300,
    tolerance=1e-4,
    verbose=False,
):
    """
    Find w >= 0 minimising || D w - target_dose ||^2 over masked voxels,
    by projected gradient descent with a step from the spectral norm.

    This recovers the beam weights that reproduce the reference plan.
    OpenKBP-Opt ships the dose but not the fluence, and the correction
    agent needs a starting plan in fluence space.
    """

    n_beamlets = D.shape[1]

    if weight_mask is None:
        weight_mask = np.ones(D.shape[0], dtype=np.float32)

    weight_mask = weight_mask.astype(np.float32, copy=False)
    target_dose = target_dose.astype(np.float32, copy=False)

    # Power iteration for the Lipschitz constant of D^T W D
    v = np.random.RandomState(0).randn(n_beamlets).astype(np.float32)
    v /= np.linalg.norm(v)

    norm = 1.0

    for _ in range(30):
        w_new = D.T @ (weight_mask * (D @ v))
        norm = np.linalg.norm(w_new)
        if norm < 1e-12:
            break
        v = w_new / norm

    step = 1.0 / max(float(norm), 1e-6)

    # Scaled backprojection start
    w = np.abs(D.T @ (weight_mask * target_dose)).astype(np.float32)
    denom = float(np.linalg.norm(D @ w)) + 1e-8
    w *= float(np.linalg.norm(target_dose)) / denom

    previous = None

    for it in range(iterations):

        residual = (D @ w) - target_dose
        w = w - step * (D.T @ (weight_mask * residual))
        np.maximum(w, 0.0, out=w)

        loss = float(np.sum(weight_mask * residual ** 2))

        if verbose and it % 50 == 0:
            print(f"    iter {it:4d}  loss {loss:.4e}")

        if previous is not None:
            if abs(previous - loss) / (abs(previous) + 1e-12) < tolerance:
                break

        previous = loss

    return w.astype(np.float32)


# ==========================================================
# Patient loading with LRU cache
# ==========================================================

_CACHE = OrderedDict()
_CACHE_LIMIT = 2   # each patient is ~300 MB as float32 CSR


def set_cache_limit(n):
    """Raise only if you have the RAM: roughly 300 MB per patient."""
    global _CACHE_LIMIT
    _CACHE_LIMIT = max(1, int(n))
    _evict()


def _evict():
    while len(_CACHE) > _CACHE_LIMIT:
        _CACHE.popitem(last=False)


def clear_cache():
    _CACHE.clear()


def load_patient(
    patient_dir,
    beam_subdivisions=1,
    cache_dir=None,
    verbose=False,
):
    """
    Load everything the correction environment needs for one patient.

    Returns a dict with:
        D                  CSR (n_voxels, n_beamlets), float32
        w0                 baseline fluence (n_beamlets,)
        baseline_dose      D @ w0, flat
        reference_dose     ground-truth dose, flat
        structure_indices  {name: voxel indices or None}
        possible_idx       voxels where dose may be nonzero
        groups             list of beamlet index arrays, one per beam
        small_structures   names with suspiciously few voxels
    """

    patient_dir = Path(patient_dir)
    key = str(patient_dir)

    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]

    if verbose:
        print(f"  loading {patient_dir.name} ...")

    D = load_dose_influence_matrix(patient_dir)

    reference_dose = _read_sparse_vector(patient_dir / "dose.csv")

    if reference_dose is None:
        raise FileNotFoundError(f"dose.csv not found in {patient_dir}")

    possible = _read_sparse_vector(
        patient_dir / "possible_dose_mask.csv", binary=True
    )

    if possible is None:
        possible = np.ones(N_VOXELS, dtype=np.float32)

    possible_idx = np.flatnonzero(possible > 0.5)

    # ---- structures ----
    structure_indices = {}
    small_structures = []

    for name in ALL_STRUCTURES:

        vec = _read_sparse_vector(
            patient_dir / f"{name}.csv", binary=True
        )

        if vec is None:
            structure_indices[name] = None
            continue

        idx = np.flatnonzero(vec > 0.5)

        if idx.size == 0:
            structure_indices[name] = None
            continue

        if idx.size < SMALL_STRUCTURE_WARN:
            small_structures.append((name, int(idx.size)))

        structure_indices[name] = idx

    if verbose and small_structures:
        for name, n in small_structures:
            print(f"    note: {name} has only {n} voxels; "
                  f"its dose statistics will be noisy")

    # ---- baseline fluence, cached to disk ----
    cache_dir = Path(cache_dir) if cache_dir else patient_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    fluence_path = cache_dir / f"{patient_dir.name}_baseline_fluence.npy"

    w0 = None

    if fluence_path.exists():
        w0 = np.load(fluence_path)

        if w0.shape[0] != D.shape[1]:
            if verbose:
                print("    cached fluence has wrong length; refitting")
            fluence_path.unlink()
            w0 = None

    if w0 is None:

        if verbose:
            print(f"  fitting baseline fluence "
                  f"({D.shape[1]} beamlets, one-off) ...")

        weight_mask = np.zeros(N_VOXELS, dtype=np.float32)
        weight_mask[possible_idx] = 1.0

        w0 = fit_fluence(
            D, reference_dose, weight_mask=weight_mask, verbose=verbose
        )

        np.save(fluence_path, w0)

    baseline_dose = np.asarray(D @ w0, dtype=np.float32).ravel()

    if verbose:
        rel = (
            np.linalg.norm(baseline_dose[possible_idx]
                           - reference_dose[possible_idx])
            / (np.linalg.norm(reference_dose[possible_idx]) + 1e-9)
        )
        print(f"    fluence fit relative error: {rel:.4f}")

    groups = load_beam_groups(
        patient_dir, D.shape[1], subdivisions=beam_subdivisions
    )

    data = {
        "name": patient_dir.name,
        "D": D,
        "w0": w0,
        "baseline_dose": baseline_dose,
        "reference_dose": reference_dose,
        "structure_indices": structure_indices,
        "possible_idx": possible_idx,
        "groups": groups,
        "small_structures": small_structures,
    }

    _CACHE[key] = data
    _evict()

    return data


def list_patients(reference_plans_dir, limit=None):
    d = Path(reference_plans_dir)

    patients = sorted(
        p for p in d.iterdir()
        if p.is_dir() and p.name.startswith("pt_")
    )

    return patients[:limit] if limit else patients
