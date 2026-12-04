# Pinned sheet onto a static box (Y-up, metres): writes scene.npz with the inputs both engines read.
# python scene_sheet.py <out.npz> [N=40] [box|moving|sphere|slope] [friction=0]  (moving: the pins
# slide 0.1 inward and 0.15 down over 0..0.5 s and a floor wall sits at y = 0.06; sphere: a sphere
# of radius 0.15 with its top at y = 0.2 instead of the box; slope: no pins, the box turned 15
# degrees about z and the sheet dropped from 3 cm above it). The friction coefficient applies to
# the sheet and every collider.
import sys
import numpy as np

def grid(nu, nv):
    F = []
    for i in range(nu):
        for j in range(nv):
            a = i * (nv + 1) + j
            b, c, d = a + nv + 1, a + nv + 2, a + 1
            F += [[a, b, c], [a, c, d]]
    return np.array(F, dtype=np.int64)

N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
x = np.linspace(-0.4, 0.4, N + 1)
X, Z = np.meshgrid(x, x, indexing="ij")
V = np.stack([X.ravel(), np.full(X.size, 0.22), Z.ravel()], 1)
F = grid(N, N)
F = F[:, [0, 2, 1]]  # normals +y
pin = np.where(np.isclose(np.abs(V[:, 0]), 0.4))[0]
# box 0.4 x 0.2 x 0.4, top at y = 0.2
BV = np.array([[sx * 0.2, sy, sz * 0.2] for sx in (-1, 1) for sy in (0.0, 0.2) for sz in (-1, 1)])
BF = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
               [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
a, b, c = BV[BF[:, 0]], BV[BF[:, 1]], BV[BF[:, 2]]
out = np.einsum("ij,ij->i", np.cross(b - a, c - a), (a + b + c) / 3 - BV.mean(0)) < 0
BF[out] = BF[out][:, [0, 2, 1]]
kind = sys.argv[3] if len(sys.argv) > 3 else "box"
extra = dict(friction=np.array([float(sys.argv[4]) if len(sys.argv) > 4 else 0.0]))
if kind == "sphere":
    extra["sphere"] = np.array([0.0, 0.05, 0.0, 0.15])
else:
    extra.update(BV=BV, BF=BF)
if kind == "moving":
    extra["pin_delta"] = np.stack([-0.1 * np.sign(V[pin, 0]), np.full(len(pin), -0.15), np.zeros(len(pin))], 1)
    extra["pin_time"] = np.array([0.0, 0.5])
    extra["wall"] = np.array([0.0, 0.06, 0.0, 0.0, 1.0, 0.0])
if kind == "slope":
    a = np.radians(15.0)
    R = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    extra["BV"] = (BV - [0.0, 0.1, 0.0]) @ R.T + [0.0, 0.1, 0.0]
    V[:, 1] = extra["BV"][:, 1].max() + 0.03
    pin = pin[:0]
np.savez(sys.argv[1], V=V, F=F, pin=pin, **extra)
print(f"sheet {len(V)} verts {len(F)} tris, {len(pin)} pins; {kind}, friction {extra['friction'][0]}")
