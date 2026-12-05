# Run a scene.npz on ppf-contact-solver through its Python frontend (needs a ppf install on PYTHONPATH).
# python run_ppf_scene.py <scene.npz> <out_dir> <frames> [friction]  (friction applies to sheet and box; default 0.35 / 0.5)
# PPF_BACKEND picks the backend (default cpu). Writes <out_dir>/ppf_frames.npy (frames+1, n, 3) in the scene's own vertex order, and the session path.
import sys, os, json, time
import numpy as np
from frontend import App

scene_path, out, frames = sys.argv[1], sys.argv[2], int(sys.argv[3])
fr = float(sys.argv[4]) if len(sys.argv) > 4 else None
os.makedirs(out, exist_ok=True)
d = np.load(scene_path)
App.set_backend(os.environ.get("PPF_BACKEND", "cpu"))
app = App.create("cadnap_cloth_" + os.path.basename(os.path.normpath(out)))
app.asset.add.tri("sheet", d["V"], d["F"])
scene = app.scene.create()
if "BV" in d:
    app.asset.add.tri("box", d["BV"], d["BF"])
    b = scene.add("box")
    b.param.set("friction", 0.5 if fr is None else fr)
    b.pin()
if "sphere" in d:
    scene.add.invisible.sphere(d["sphere"][:3].tolist(), float(d["sphere"][3]))
s = scene.add("sheet")
(s.param.set("model", "baraff-witkin").set("density", 1.0).set("young-mod", 5500.0)
    .set("poiss-rat", 0.35).set("bend", 4.3).set("friction", 0.35 if fr is None else fr))
if len(d["pin"]):
    held = s.pin(d["pin"].tolist())
    if "pin_delta" in d:
        held.move_by(d["pin_delta"], *d["pin_time"].tolist())
if "wall" in d:
    scene.add.invisible.wall(d["wall"][:3].tolist(), d["wall"][3:].tolist())
scene = scene.build()
session = app.session.create(scene)
# cadnap-cloth's Params defaults: one step a frame, solved until it covers 99 % of its dt.
session.param.set("frames", frames).set("dt", 1 / 60).set("target-toi", 0.99).set("fps", 60)
session = session.build()
t0 = time.perf_counter()
session.start(force=True, blocking=True)
wall = time.perf_counter() - t0
last = session.get.latest_frame()
assert last == frames, (last, frames)
V = d["V"]
v0 = session.get.vertex(0)[0]
key = lambda P: [tuple(r) for r in np.round(np.asarray(P, dtype=np.float64) * 1e5).astype(np.int64)]
where = {k: i for i, k in enumerate(key(v0))}
assert len(where) == len(v0) == len(V), (len(where), len(v0), len(V))
perm = np.array([where[k] for k in key(V)])
X = np.stack([np.asarray(session.get.vertex(k)[0])[perm] for k in range(frames + 1)])
np.save(os.path.join(out, "ppf_frames.npy"), X.astype(np.float32))
tpf = session.get.log.numbers("time-per-frame")
json.dump(dict(wall_s=wall, solver_s=float(sum(n for _, n in tpf)) / 1000, session=session.info.path,
               frames=frames, perm=perm.tolist()), open(os.path.join(out, "ppf.json"), "w"))
print(json.dumps(dict(wall_s=wall, session=session.info.path)))
