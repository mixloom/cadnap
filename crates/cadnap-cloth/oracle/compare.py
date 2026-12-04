"""Oracle comparison of cadnap-cloth against ppf-contact-solver on one scene.

    python scene_sheet.py sheet.npz                       # the scene both engines read
    python run_ppf_scene.py sheet.npz out/ppf 60          # ppf (needs a ppf install)
    python compare.py sheet.npz out/ppf/ppf_frames.npy out --pkg <wasm-bindgen --target nodejs dir>
                      [--ref out/ppf_cuda/ppf_frames.npy ...]

Runs the port natively twice (the bytes must match) and in wasm through run_wasm.mjs, then per
frame: the largest and RMS vertex distance to ppf, and that no sheet vertex is inside the box (or
no vertex, edge midpoint or triangle centroid inside the sphere) and no edge crosses a triangle
(sheet against box, sheet against itself). Each --ref is another ppf
run of the same scene (another backend or vertex order); its distance to the first is ppf's own
spread, printed beside the port's, and sets the tolerance (below). Run from the cadnap checkout;
all paths are arguments.
"""
import argparse, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# The tolerance is ppf's own spread: over the whole run, the port's largest and RMS distance to
# ppf may be at most TIMES the largest and RMS distance between ppf runs that differ only in
# rounding (another backend, another face order), and never needs to be under FLOOR_MM. The port
# is a third such implementation (no FMA contraction, its own summation order), so it is not
# expected to sit closer to ppf than ppf sits to itself.
TIMES, FLOOR_MM = 2.0, (1.0, 0.1)


def edges_of(F):
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return np.unique(E, axis=0)


def crossings(P, E, Q, T, skip_shared):
    """Pairs of segment P[E] and triangle Q[T] that cross (Moller-Trumbore on the segment)."""
    a, b = P[E[:, 0]], P[E[:, 1]]
    lo_e, hi_e = np.minimum(a, b), np.maximum(a, b)
    t0, t1, t2 = Q[T[:, 0]], Q[T[:, 1]], Q[T[:, 2]]
    lo_t, hi_t = np.minimum(np.minimum(t0, t1), t2), np.maximum(np.maximum(t0, t1), t2)
    hits = 0
    for s in range(0, len(E), 512):
        sl = slice(s, s + 512)
        near = np.all((lo_e[sl, None] <= hi_t[None]) & (hi_e[sl, None] >= lo_t[None]), axis=2)
        i, j = np.nonzero(near)
        i += s
        if skip_shared:
            shared = (E[i, :, None] == T[j, None, :]).any(axis=(1, 2))
            i, j = i[~shared], j[~shared]
        if not len(i):
            continue
        d = b[i] - a[i]
        e1, e2 = t1[j] - t0[j], t2[j] - t0[j]
        h = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > 1e-20
        f = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        sv = a[i] - t0[j]
        u = f * np.einsum("ij,ij->i", sv, h)
        q = np.cross(sv, e1)
        v = f * np.einsum("ij,ij->i", d, q)
        t = f * np.einsum("ij,ij->i", e2, q)
        hits += int(np.sum(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)))
    return hits


def inside_box(P, BV, BF):
    a = BV[BF[:, 0]]
    n = np.cross(BV[BF[:, 1]] - a, BV[BF[:, 2]] - a)  # outward
    return int(np.sum(np.all(np.einsum("pfi,fi->pf", P[:, None] - a[None], n) < 0, axis=1)))


def inside_sphere(P, F, s):
    E = edges_of(F)
    points = np.concatenate([P, P[E].mean(1), P[F].mean(1)])
    return int(np.sum(np.linalg.norm(points - s[:3], axis=1) < s[3]))


def run_native(scene_dir, frames, out):
    cmd = ["cargo", "run", "--quiet", "--release", "-p", "cadnap-cloth", "--example", "sheet", "--", scene_dir, str(frames), out]
    return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("ppf_frames")
    ap.add_argument("work")
    ap.add_argument("--pkg", help="cadnap-wasm bound for Node; skips wasm when absent")
    ap.add_argument("--ref", action="append", default=[], help="another ppf run of the same scene")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    d = np.load(a.scene)
    scene_dir = os.path.join(a.work, "scene")
    os.makedirs(scene_dir, exist_ok=True)
    for name in os.listdir(scene_dir):
        os.remove(os.path.join(scene_dir, name))
    for k in d.files:
        t = np.uint32 if k in ("F", "pin", "BF") else np.float32
        d[k].astype(t).tofile(os.path.join(scene_dir, f"{k}.{'f32' if t == np.float32 else 'u32'}"))
    ppf = np.load(a.ppf_frames)
    frames, n = ppf.shape[0] - 1, ppf.shape[1]
    load = lambda path: np.fromfile(path, dtype=np.float32).reshape(-1, n, 3)

    runs, report = {}, {}
    first, second = os.path.join(a.work, "native_1.f32"), os.path.join(a.work, "native_2.f32")
    report["native_s"] = run_native(scene_dir, frames, first)["seconds"]
    run_native(scene_dir, frames, second)
    report["native_runs_identical"] = open(first, "rb").read() == open(second, "rb").read()
    runs["native"] = load(first)
    if a.pkg and ("wall" in d or "pin_delta" in d or "sphere" in d):
        print("wasm skipped: the wasm binding takes fixed pins and one static mesh")
    elif a.pkg:
        out = os.path.join(a.work, "wasm.f32")
        r = subprocess.run(["node", os.path.join(HERE, "run_wasm.mjs"), a.pkg, scene_dir, str(frames), out], check=True, capture_output=True, text=True)
        report["wasm_s"] = json.loads(r.stdout)["seconds"]
        report["wasm_equals_native"] = open(out, "rb").read() == open(first, "rb").read()
        runs["wasm"] = load(out)

    F = d["F"]
    E = edges_of(F)
    dist = lambda A, B, f: np.linalg.norm(A[f] - B[f], axis=1)
    refs = [np.load(p) for p in a.ref]
    print("frame | port vs ppf max / rms mm | ppf spread max / rms mm | inside box or wall | edge crossings box, self")
    ok = bool(refs)
    if refs:
        each = [[dist(R, ppf, f) for f in range(frames + 1)] for R in refs]
        spread_max = max(e.max() for r in each for e in r) * 1e3
        spread_rms = max(np.sqrt((e ** 2).mean()) for r in each for e in r) * 1e3
        report["ppf_spread_max_mm"], report["ppf_spread_rms_mm"] = float(spread_max), float(spread_rms)
        limit = (max(TIMES * spread_max, FLOOR_MM[0]), max(TIMES * spread_rms, FLOOR_MM[1]))
        report["tolerance_max_mm"], report["tolerance_rms_mm"] = float(limit[0]), float(limit[1])
    for name, X in runs.items():
        worst = [0.0, 0.0]
        for f in range(frames + 1):
            e = dist(X, ppf, f)
            mx, rms = float(e.max()) * 1e3, float(np.sqrt((e ** 2).mean())) * 1e3
            worst = [max(worst[0], mx), max(worst[1], rms)]
            spread = [dist(R, ppf, f) for R in refs]
            sp = f"{max(s.max() for s in spread) * 1e3:.3f} / {max(np.sqrt((s ** 2).mean()) for s in spread) * 1e3:.4f}" if refs else "-"
            inside = inside_box(X[f], d["BV"], d["BF"]) if "BV" in d else inside_sphere(X[f], F, d["sphere"])
            if "wall" in d:  # free vertices stay on the wall's side
                free = np.setdiff1d(np.arange(n), d["pin"])
                inside += int(np.sum((X[f][free] - d["wall"][:3]) @ d["wall"][3:] < 0))
            box_hits = 0
            if "BV" in d:
                BV, BF = d["BV"], d["BF"]
                box_hits = crossings(X[f], E, BV, BF, False) + crossings(BV, edges_of(BF), X[f], F, False)
            self_hits = crossings(X[f], E, X[f], F, True)
            ok &= inside == 0 and box_hits == 0 and self_hits == 0
            if name == "native" and (f % 5 == 0 or f == 1):
                print(f"{f:5d} | {mx:.3f} / {rms:.4f} | {sp} | {inside} | {box_hits}, {self_hits}")
        report[f"{name}_max_mm"], report[f"{name}_rms_mm"] = float(worst[0]), float(worst[1])
        ok &= bool(refs) and worst[0] <= limit[0] and worst[1] <= limit[1]
    report["penetration_free_and_within_tolerance"] = bool(ok)  # False without a --ref
    print(json.dumps(report, indent=1))
    sys.exit(0 if ok and report["native_runs_identical"] else 1)


if __name__ == "__main__":
    main()
