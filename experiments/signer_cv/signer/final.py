import collections
import csv
import json
import os
import sys

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cluster

FINE = float(os.environ.get("FINE", 0.3))
COARSE = float(os.environ.get("COARSE", 0.5))
FACE_SIM = float(os.environ.get("FACE_SIM", 0.65))


class Union:
    def __init__(self):
        self.parent = {}

    def find(self, a):
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def join(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def face_pairs(meta):
    fd = cluster.OUT.parent / "out_face"
    f = np.load(fd / "features.npz")
    fmeta = {}
    for line in open(fd / "meta.jsonl", encoding="utf-8"):
        m = json.loads(line)
        fmeta[m["sample_id"]] = m
    fid = list(f["ids"])
    keep = [i for i in range(len(fid)) if f["has_face"][i] and fmeta[fid[i]].get("face_prob", 0) > 0.97 and fmeta[fid[i]].get("face_area", 0) > 0.01]
    e = f["emb"][keep]
    sim = e @ e.T
    out = []
    for a in range(len(keep)):
        for b in range(a + 1, len(keep)):
            if sim[a, b] >= FACE_SIM:
                out.append((fid[keep[a]], fid[keep[b]], float(sim[a, b])))
    return out, {fid[i] for i in keep}


def link_groups(ids, meta, avaaz):
    links = collections.defaultdict(list)
    near = collections.defaultdict(list)
    for row in csv.DictReader(open(avaaz / "data/processed/near_dups.csv", encoding="utf-8")):
        near[row["group_id"]].append(row["sample_id"])
    links["near_dup"] = [v for v in near.values() if len(v) > 1]
    pure = cluster.pure_sessions(ids, meta)
    by = collections.defaultdict(list)
    for s, (g, _) in pure.items():
        by[g].append(s)
    links["pure_session"] = list(by.values())
    second = collections.defaultdict(list)
    for s in ids:
        m = meta[s]
        if m["media"] == "video" and m.get("created_1904"):
            second[(m["created_1904"], (m.get("handler") or "")[:10])].append(s)
    if os.environ.get("USE_SECOND"):
        links["same_second"] = [v for v in second.values() if len(v) > 1]
    return links


def components(base, groups, pairs):
    u = Union()
    for s, lab in base.items():
        u.join(("s", s), ("c", lab))
    for g in groups:
        for s in g[1:]:
            if s in base and g[0] in base:
                u.join(("s", g[0]), ("s", s))
    for a, b, _ in pairs:
        if a in base and b in base:
            u.join(("s", a), ("s", b))
    roots = {s: u.find(("s", s)) for s in base}
    order = {}
    for s in sorted(base):
        order.setdefault(roots[s], len(order))
    return {s: order[roots[s]] for s in base}


def pair_recall(assign, pairs):
    if not pairs:
        return None
    return round(sum(assign[a] == assign[b] for a, b, _ in pairs) / len(pairs), 3)


def describe(assign, meta):
    sizes = collections.Counter(assign.values())
    vals = sorted(sizes.values())
    return {
        "n": len(sizes),
        "singletons": sum(1 for v in vals if v == 1),
        "median": vals[len(vals) // 2],
        "p90": vals[int(len(vals) * 0.9)],
        "max": vals[-1],
        "max_share": round(vals[-1] / len(assign), 3),
        "in_size_ge32": round(sum(v for v in vals if v >= 32) / len(assign), 3),
    }


def main():
    avaaz = cluster.AVAAZ
    ids, d, meta, qt = cluster.load()
    x = cluster.features(ids, d, meta, qt)
    x = x[:, np.linalg.norm(x, axis=0) > 0]
    z = linkage(pdist(x, "cosine"), "average")
    fine = dict(zip(ids, fcluster(z, FINE, "distance")))
    coarse = dict(zip(ids, fcluster(z, COARSE, "distance")))
    links = link_groups(ids, meta, avaaz)
    all_groups = [g for v in links.values() for g in v]
    faces, face_ids = face_pairs(meta)
    report = {"links": {k: len(v) for k, v in links.items()}, "face_pairs": len(faces), "face_samples": len(face_ids)}
    fine_nf = components(fine, all_groups, [])
    coarse_nf = components(coarse, all_groups, [])
    report["heldout_face_recall_fine"] = pair_recall(fine_nf, faces)
    report["heldout_face_recall_coarse"] = pair_recall(coarse_nf, faces)
    signer = components(fine, all_groups, faces)
    group_base = {s: ("g", coarse[s]) for s in ids}
    u = Union()
    for s in ids:
        u.join(("s", s), group_base[s])
        u.join(("s", s), ("f", signer[s]))
    roots = {s: u.find(("s", s)) for s in ids}
    order = {}
    for s in sorted(ids):
        order.setdefault(roots[s], len(order))
    group = {s: order[roots[s]] for s in ids}
    report["signer"] = describe(signer, meta)
    report["group"] = describe(group, meta)
    sizes = collections.Counter(signer.values())
    evidence = collections.defaultdict(set)
    for kind, groups in links.items():
        for g in groups:
            for s in g:
                evidence[s].add(kind)
    for a, b, _ in faces:
        evidence[a].add("face")
        evidence[b].add("face")
    with open(cluster.OUT / "signer_ids.csv", "w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["sample_id", "signer_id", "signer_group", "signer_size", "letter", "media", "evidence"])
        for s in ids:
            w.writerow([s, f"S{signer[s]:05d}", f"G{group[s]:04d}", sizes[signer[s]], meta[s]["letter"], meta[s]["media"], "|".join(sorted(evidence[s]))])
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
