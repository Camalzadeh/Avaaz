import json
import os
import sys

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cluster

configs = [tuple(float(v) for v in c.split(",")) for c in os.environ["CONFIGS"].split(";")]
threshs = [float(t) for t in os.environ.get("THRESHS", "0.2,0.3,0.4,0.5").split(",")]
ids, d, meta, qt = cluster.load()
for ws, wf, wh, wd in configs:
    cluster.W_SCENE, cluster.W_FULL, cluster.W_HAND, cluster.W_DEV = ws, wf, wh, wd
    x = cluster.features(ids, d, meta, qt)
    x = x[:, np.linalg.norm(x, axis=0) > 0]
    z = linkage(pdist(x, "cosine"), "average")
    for t in threshs:
        labels = fcluster(z, t, "distance")
        r = cluster.evaluate(ids, labels, meta)
        r.pop("largest")
        print(json.dumps({"w": [ws, wf, wh, wd], "t": t, **r}), flush=True)
