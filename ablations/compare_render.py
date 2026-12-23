"""compare_render.py LIFT.png RENDER.tif OUT.json [COLUMN,COLUMN...]: agreement of the lift read on a public segment (lift_view.py) with the open-data render of the same
reader on the same segment. Pixels where both are above 0, every 4th row and column. Pearson correlation, AUC of the lift for the pixels where the render is
at least 128 of 255, and the same correlation with the lift mirrored left to right or shifted sideways (what chance alignment gives). The render is
another prediction, not ground truth. With COLUMNS the correlation is also given for the parts between these columns."""
import json, sys

import numpy as np
import tifffile
from PIL import Image
from sklearn.metrics import roc_auc_score

Image.MAX_IMAGE_PIXELS = None
a = np.array(Image.open(sys.argv[1])).astype(np.float32); b = tifffile.imread(sys.argv[2]); b = (b if b.ndim == 2 else b[..., 0]).astype(np.float32)
assert a.shape == b.shape, (a.shape, b.shape)


def corr(x):
    x, y = x[::4, ::4], b[::4, ::4]; k = (x > 0) & (y > 0); return round(float(np.corrcoef(x[k], y[k])[0, 1]), 3)


x, y = a[::4, ::4], b[::4, ::4]; k = (x > 0) & (y > 0); t = y[k] >= 128
res = dict(shape=list(a.shape), pixels=int(k.sum()), correlation=corr(a), auc_for_render_ge_128=round(float(roc_auc_score(t, x[k])), 3), share_render_ge_128=round(float(t.mean()), 3),
           correlation_mirrored=corr(a[:, ::-1]), correlation_shifted={str(d): corr(np.roll(a, d, 1)) for d in (-2100, -1400, -700, 700, 1400, 2100)})
cut = [0, *(int(v) for v in sys.argv[4].split(",")), a.shape[1]] if len(sys.argv) > 4 else []
if cut:
    part = lambda p, q: (x[:, p // 4:q // 4], y[:, p // 4:q // 4])
    res["correlation_by_columns"] = {f"{p}-{q}": round(float(np.corrcoef(*(v[(part(p, q)[0] > 0) & (part(p, q)[1] > 0)] for v in part(p, q)))[0, 1]), 3) for p, q in zip(cut, cut[1:])}
json.dump(res, open(sys.argv[3], "w"), indent=1); print(json.dumps(res))
