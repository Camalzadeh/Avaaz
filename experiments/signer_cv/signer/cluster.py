import collections
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering

OUT = Path(sys.argv[1])
AVAAZ = Path(sys.argv[2])
W_SCENE = float(os.environ.get("W_SCENE", 1.0))
W_FULL = float(os.environ.get("W_FULL", 0.5))
W_HAND = float(os.environ.get("W_HAND", 0.5))
W_DEV = float(os.environ.get("W_DEV", 0.15))
THRESH = float(os.environ.get("THRESH", 0.5))
SESSION_GAP = 600


def norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def load():
    d = np.load(OUT / "dino.npz")
    ids = list(d["ids"])
    meta = {}
    for line in open(OUT / "meta_all.jsonl", encoding="utf-8"):
        m = json.loads(line)
        meta[m["sample_id"]] = m
    qt = json.load(open(OUT / "qt.json"))
    return ids, d, meta, qt


def device_signature(sid, meta, qt):
    m = meta[sid]
    if m["media"] == "image":
        q = qt.get(sid, {})
        return ("img", q.get("qt"), tuple(m["raw_size"]), q.get("progressive"))
    return ("vid", (m.get("handler") or "")[:10], tuple(m.get("raw_size") or []))


def sessions(ids, meta):
    vids = sorted((meta[s]["created_1904"], s) for s in ids if meta[s]["media"] == "video")
    label, current, last = {}, -1, None
    for t, s in vids:
        if last is None or t - last > SESSION_GAP:
            current += 1
        label[s] = current
        last = t
    return label


def features(ids, d, meta, qt):
    scene, full, hand = norm(d["scene"]), norm(d["full"]), norm(d["hand"])
    has_hand = d["has_hand"]
    hand = np.where(has_hand[:, None], hand, 0.0)
    sigs = [device_signature(s, meta, qt) for s in ids]
    counts = collections.Counter(sigs)
    rare = {s for s, c in counts.items() if c <= 300}
    vocab = {s: i for i, s in enumerate(sorted(rare, key=str))}
    dev = np.zeros((len(ids), len(vocab)), np.float32)
    for row, s in enumerate(sigs):
        if s in vocab:
            dev[row, vocab[s]] = 1.0
    parts = [np.sqrt(W_SCENE) * scene, np.sqrt(W_FULL) * full, np.sqrt(W_HAND) * hand, np.sqrt(W_DEV) * dev]
    return np.concatenate(parts, axis=1)


def pure_sessions(ids, meta):
    sess = sessions(ids, meta)
    by = collections.defaultdict(list)
    for s, g in sess.items():
        by[g].append(s)
    pure = {}
    for g, members in by.items():
        handlers = {(meta[s].get("handler") or "")[:10] for s in members}
        letters = collections.Counter(meta[s]["letter"] for s in members)
        if len(members) >= 3 and len(handlers) == 1 and max(letters.values()) == 1:
            handler = next(iter(handlers))
            for s in members:
                pure[s] = (g, handler)
    return pure


def evaluate(ids, labels, meta):
    pure = pure_sessions(ids, meta)
    sess = {s: v[0] for s, v in pure.items()}
    by = collections.defaultdict(list)
    for s, lab in zip(ids, labels):
        if s in sess:
            by[sess[s]].append(lab)
    pairs_same = pairs_total = 0
    for labs in by.values():
        c = collections.Counter(labs)
        n = len(labs)
        pairs_total += n * (n - 1) // 2
        pairs_same += sum(v * (v - 1) // 2 for v in c.values())
    near = {}
    for row in csv.DictReader(open(AVAAZ / "data/processed/near_dups.csv", encoding="utf-8")):
        near[row["sample_id"]] = row["group_id"]
    lab_of = dict(zip(ids, labels))
    groups = collections.defaultdict(list)
    for s, g in near.items():
        if s in lab_of:
            groups[g].append(lab_of[s])
    nd_total = nd_same = 0
    for labs in groups.values():
        if len(labs) > 1:
            c = collections.Counter(labs)
            nd_total += len(labs) * (len(labs) - 1) // 2
            nd_same += sum(v * (v - 1) // 2 for v in c.values())
    lab_all = dict(zip(ids, labels))
    pv = list(pure)
    cross_same = cross_total = 0
    for i in range(len(pv)):
        a = pure[pv[i]]
        for j in range(i + 1, len(pv)):
            b = pure[pv[j]]
            if a[0] != b[0] and a[1] != b[1]:
                cross_total += 1
                cross_same += lab_all[pv[i]] == lab_all[pv[j]]
    sizes = collections.Counter(labels)
    members = collections.defaultdict(list)
    for s, lab in zip(ids, labels):
        members[lab].append(meta[s]["letter"])
    big = [v for v in members.values() if len(v) >= 10]
    dominance = [collections.Counter(v).most_common(1)[0][1] / len(v) for v in big]
    letters = [len(set(v)) for v in big]
    return {
        "clusters_ge10": len(big),
        "in_clusters_ge10": round(sum(len(v) for v in big) / len(labels), 3),
        "letter_dominance": round(float(np.mean(dominance)) if dominance else 0, 3),
        "letters_per_cluster": round(float(np.median(letters)) if letters else 0, 1),
        "clusters": len(sizes),
        "singletons": sum(1 for v in sizes.values() if v == 1),
        "largest": sizes.most_common(5),
        "session_pair_recall": round(pairs_same / max(pairs_total, 1), 3),
        "pure_sessions": len(set(sess.values())),
        "cross_device_false_merge": round(cross_same / max(cross_total, 1), 4),
        "neardup_pair_recall": round(nd_same / max(nd_total, 1), 3),
        "share_in_top10": round(sum(v for _, v in sizes.most_common(10)) / len(labels), 3),
    }


def main():
    ids, d, meta, qt = load()
    x = features(ids, d, meta, qt)
    model = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=THRESH)
    labels = model.fit_predict(x)
    report = evaluate(ids, labels, meta)
    print(json.dumps(report, default=int))
    if os.environ.get("SAVE"):
        with open(OUT / os.environ["SAVE"], "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample_id", "cluster"])
            for s, lab in zip(ids, labels):
                writer.writerow([s, int(lab)])


if __name__ == "__main__":
    main()
