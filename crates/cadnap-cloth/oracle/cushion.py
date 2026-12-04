"""A boxed cushion: a three-panel cover (UV-shrunk 5 %) sewn shut by vertex stitches over a static
rounded foam block on a floor (Y-up, metres; ppf spike case A, 13.8k cover triangles).

    python cushion.py <work dir> [--frames 240] [--pkg <wasm-bindgen --target nodejs dir>]
                      [--ppf <ppf's final pose, .obj in input vertex order>]

Runs the port natively (and in wasm with --pkg; the bytes must match), then checks: no edge
crosses a triangle (cover against foam and floor, cover against itself) every 10 frames and at the
end; every seam closes to 1.5 mm; the cover settles (no vertex moves 0.5 mm in a frame from some
frame on). With --ppf it prints the largest and RMS distance of the last frame to ppf's, for the
record only: ppf's session also had friction, which the port does not have yet. Run from the
cadnap checkout.
"""
import argparse, json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare import HERE, crossings, edges_of, run_native

SEAM_MM, SETTLE_MM = 1.5, 0.5


def grid(nu, nv, offset=0):
    F = []
    for i in range(nu):
        for j in range(nv):
            a = offset + i * (nv + 1) + j
            b, c, d = a + nv + 1, a + nv + 2, a + 1
            F += [[a, b, c], [a, c, d]]
    return np.array(F, dtype=np.int64)


def orient_outward(V, F, center):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), (a + b + c) / 3 - center) < 0
    F = F.copy()
    F[flip] = F[flip][:, [0, 2, 1]]
    return F


def rounded_box(h, r):
    def axis(h, m):
        band = np.linspace(0, r, 6)
        return np.concatenate([-h + band[:-1], np.linspace(-h + r, h - r, m), h - r + band[1:]])

    ax = [axis(h[0], 40), axis(h[1], 10), axis(h[2], 40)]
    Vs, Fs, n = [], [], 0
    for k in range(3):
        u, v = [d for d in range(3) if d != k]
        U, W = np.meshgrid(ax[u], ax[v], indexing="ij")
        for s in (-1, 1):
            P = np.zeros((U.size, 3))
            P[:, u], P[:, v], P[:, k] = U.ravel(), W.ravel(), s * h[k]
            Vs.append(P)
            Fs.append(grid(len(ax[u]) - 1, len(ax[v]) - 1, n))
            n += len(P)
    V, inv = np.unique(np.round(np.concatenate(Vs), 9), axis=0, return_inverse=True)
    F = inv.reshape(-1)[np.concatenate(Fs)]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    inner = np.clip(V, -(h - r), h - r)
    d = V - inner
    ln = np.linalg.norm(d, axis=1, keepdims=True)
    V = np.where(ln > 0, inner + r * d / np.maximum(ln, 1e-12), V)
    return V, orient_outward(V, F, np.zeros(3))


def scene():
    """Foam 600 x 150 x 600 mm (20 mm rounds) 12 mm above a 2 x 2 m floor; a cover with 8 mm ease
    whose top and bottom panels sit 4 mm from the side band, one stitch per seam vertex pair."""
    foam_h, foam_y0 = np.array([0.3, 0.075, 0.3]), 0.012
    V, F = rounded_box(foam_h, 0.02)
    foam = (V + [0, foam_y0 + foam_h[1], 0], F)
    x = np.linspace(-1, 1, 9)
    X, Z = np.meshgrid(x, x, indexing="ij")
    V = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1)
    floor = (V, orient_outward(V, grid(8, 8), np.array([0, -1.0, 0])))

    ease, gap, N = 0.008, 0.004, 48
    s = foam_h[0] + ease
    y_bot, y_top = 0.004, foam_y0 + 2 * foam_h[1] + ease
    c = np.linspace(-s, s, N + 1)
    X, Z = np.meshgrid(c, c, indexing="ij")
    top = np.stack([X.ravel(), np.full(X.size, y_top), Z.ravel()], 1)
    bot = np.stack([X.ravel(), np.full(X.size, y_bot), Z.ravel()], 1)
    per = ([(i, 0) for i in range(N)] + [(N, j) for j in range(N)]
           + [(i, N) for i in range(N, 0, -1)] + [(0, j) for j in range(N, 0, -1)])
    M = int(round((y_top - y_bot - 2 * gap) / (2 * s / N)))
    ys = np.linspace(y_bot + gap, y_top - gap, M + 1)
    band = np.array([[c[i], y, c[j]] for i, j in per for y in ys])
    arc = np.arange(4 * N) * (2 * s / N)
    n = len(top)
    V = np.concatenate([top, bot, band])
    UV = np.concatenate([top[:, [0, 2]], bot[:, [0, 2]], np.array([[a, y] for a in arc for y in ys])])
    off, Fband = 2 * n, []
    for p in range(4 * N):
        q = (p + 1) % (4 * N)
        for k in range(M):
            a, b = off + p * (M + 1) + k, off + q * (M + 1) + k
            Fband += [[a, b, b + 1], [a, b + 1, a + 1]]
    F = np.concatenate([grid(N, N), grid(N, N, n), np.array(Fband)])
    F = orient_outward(V, F, np.array([0, (y_top + y_bot) / 2, 0]))
    S = []
    for p, (i, j) in enumerate(per):
        S.append([i * (N + 1) + j, off + p * (M + 1) + M])
        S.append([n + i * (N + 1) + j, off + p * (M + 1)])
    return V, F, UV, np.array(S), foam, floor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--pkg", help="cadnap-wasm bound for Node; skips wasm when absent")
    ap.add_argument("--ppf", help="ppf's final cover pose (.obj, input vertex order)")
    a = ap.parse_args()
    V, F, UV, S, foam, floor = scene()
    BV = np.concatenate([foam[0], floor[0]])
    BF = np.concatenate([foam[1], floor[1] + len(foam[0])])
    d = os.path.join(a.work, "scene")
    os.makedirs(d, exist_ok=True)
    arrays = {"V.f32": V, "F.u32": F, "UV.f32": UV, "pin.u32": np.zeros(0), "BV.f32": BV, "BF.u32": BF,
              "stitch.u32": S, "stitch_k.f32": np.full(len(S), 10.0),
              # cover: density, young, poisson, bend, shrink-x, shrink-y (ppf's denim, shrunk 5 %)
              "material.f32": np.array([1.0, 10000.0, 0.25, 10.0, 0.95, 0.95])}
    for name, x in arrays.items():
        x.astype(np.uint32 if name.endswith("u32") else np.float32).tofile(os.path.join(d, name))
    print(f"cover {len(V)} verts {len(F)} tris, {len(S)} stitches; colliders {len(BF)} tris")

    report = {}
    native = os.path.join(a.work, "native.f32")
    report["native_s"] = run_native(d, a.frames, native)["seconds"]
    if a.pkg:
        out = os.path.join(a.work, "wasm.f32")
        r = subprocess.run(["node", os.path.join(HERE, "run_wasm.mjs"), a.pkg, d, str(a.frames), out],
                           check=True, capture_output=True, text=True)
        report["wasm_s"] = json.loads(r.stdout)["seconds"]
        report["wasm_equals_native"] = open(out, "rb").read() == open(native, "rb").read()
    X = np.fromfile(native, dtype=np.float32).reshape(a.frames + 1, len(V), 3).astype(np.float64)

    E, EB = edges_of(F), edges_of(BF)
    hits = 0
    for f in sorted({*range(0, a.frames + 1, 10), a.frames}):
        hits += crossings(X[f], E, BV, BF, False) + crossings(BV, EB, X[f], F, False)
        hits += crossings(X[f], E, X[f], F, True)
    report["edge_crossings"] = hits
    seam = np.linalg.norm(X[-1][S[:, 0]] - X[-1][S[:, 1]], axis=1) * 1e3
    report["seam_max_mm"], report["seam_mean_mm"] = float(seam.max()), float(seam.mean())
    move = np.linalg.norm(np.diff(X, axis=0), axis=2).max(1) * 1e3
    still = np.nonzero(move >= SETTLE_MM)[0]
    report["settled_at_frame"] = int(still[-1]) + 1 if len(still) else 0
    report["last_frame_move_mm"] = float(move[-1])
    if a.ppf:
        P = np.array([[float(t) for t in l.split()[1:4]] for l in open(a.ppf) if l.startswith("v ")])
        e = np.linalg.norm(X[-1] - P, axis=1) * 1e3
        report["vs_ppf_max_mm"], report["vs_ppf_rms_mm"] = float(e.max()), float(np.sqrt((e ** 2).mean()))
    print(json.dumps(report, indent=1))
    ok = (hits == 0 and seam.max() <= SEAM_MM and report["settled_at_frame"] < a.frames
          and report.get("wasm_equals_native", True))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
