import numpy as np
from helper import load, write_results

X, y, value = load()
X5 = X[:, :5]                               # X1..X5
n = len(X5)
items = []

# 3.1 standardise and K-means from scratch
mu = X5.mean(axis=0)
sd = X5.std(axis=0, ddof=1)
S = (X5 - mu) / sd


def kmeans(K):
    step = n // K
    cent = np.array([S[j * step] for j in range(K)])
    prev = None
    passes = 0
    while True:
        passes += 1
        d2 = ((S[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
        assign = np.argmin(d2, axis=1)            # ties -> lower index
        if prev is not None and np.array_equal(assign, prev):
            break
        prev = assign
        for k in range(K):
            if np.any(assign == k):
                cent[k] = S[assign == k].mean(axis=0)
    wcss = float(np.sum((S - cent[assign]) ** 2))
    return assign, cent, wcss, passes


wcss = {}
results = {}
for K in range(2, 7):
    a, c, w_, p_ = kmeans(K)
    wcss[K] = w_
    results[K] = (a, c, p_)
    items.append((f"wcss_k{K}", w_))
    print("K", K, "passes", p_, "wcss", w_)

# 3.2 elbow
elbow_k = None
for K in (3, 4, 5):
    if wcss[K] - wcss[K + 1] < 0.5 * (wcss[K - 1] - wcss[K]):
        elbow_k = K
        break
items.append(("elbow_k", elbow_k))

# 3.3 profile K = 3 segments, ordered by ascending mean X3 (original units)
a3 = results[3][0]
raw_x3 = X5[:, 2]
order = sorted(range(3), key=lambda k: X5[a3 == k, 2].mean())
seg_of = np.zeros(n, dtype=int)
seg_names = "ABC"
for new, old in enumerate(order):
    seg_of[a3 == old] = new
rows = ["segment,size,mean_X1,mean_X2,mean_X3,mean_X4,mean_X5,outcome_rate,mean_value"]
sizes = {}
for s in range(3):
    m = seg_of == s
    sizes[seg_names[s]] = int(m.sum())
    items.append((f"size_segment_{seg_names[s]}", int(m.sum())))
    means = X5[m].mean(axis=0)
    rows.append(f"{seg_names[s]},{int(m.sum())}," + ",".join(f"{v:.4f}" for v in means)
                + f",{y[m].mean():.4f},{value[m].mean():.4f}")
open("outputs/part3_segments.csv", "w").write("\n".join(rows) + "\n")
assert sum(sizes.values()) == 800

# 3.4 hierarchical clustering on the supplied table
D = np.array([
    [0.0, 7.9, 7.4, 2.9, 2.9, 6.1],
    [7.9, 0.0, 1.4, 5.9, 5.3, 2.0],
    [7.4, 1.4, 0.0, 5.8, 4.6, 1.3],
    [2.9, 5.9, 5.8, 0.0, 2.8, 4.5],
    [2.9, 5.3, 4.6, 2.8, 0.0, 3.4],
    [6.1, 2.0, 1.3, 4.5, 3.4, 0.0]])


def name(c):
    return "+".join(f"E{i+1}" for i in sorted(c))


def link(A, B, kind):
    v = [D[i, j] for i in A for j in B]
    if kind == "single":
        return min(v)
    if kind == "complete":
        return max(v)
    return sum(v) / len(v)


def agglom(kind):
    clusters = [[i] for i in range(6)]
    merges, partitions = [], [list(clusters)]
    while len(clusters) > 1:
        best = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                d = link(clusters[a], clusters[b], kind)
                if best is None or d < best[0]:
                    best = (d, a, b)
        d, a, b = best
        ca, cb = clusters[a], clusters[b]
        if min(ca) > min(cb):
            ca, cb = cb, ca
        merges.append((kind, len(merges) + 1, name(ca), name(cb), d))
        new = sorted(ca + cb)
        clusters = [c for i, c in enumerate(clusters) if i not in (a, b)] + [new]
        partitions.append(list(clusters))
    return merges, partitions


hrows = ["linkage,merge_no,cluster_a,cluster_b,height"]
cut_info = {}
for kind in ("single", "complete", "average"):
    merges, parts = agglom(kind)
    for m in merges:
        hrows.append(f"{m[0]},{m[1]},{m[2]},{m[3]},{m[4]:.4f}")
    h = [m[4] for m in merges]
    gaps = [h[i + 1] - h[i] for i in range(4)]
    k_star = int(np.argmax(gaps)) + 1           # merges below the cut
    n_clusters = 6 - k_star
    items.append((f"{kind}_clusters_at_cut", n_clusters))
    members = [name(c) for c in parts[k_star]]
    print(kind, "cut after", k_star, "merges, clusters:", members)
open("outputs/part3_hierarchical.csv", "w").write("\n".join(hrows) + "\n")

# 3.5 PCA by seven steps on the standardised matrix
mean_vec = S.mean(axis=0)                  # zeros
Xc = S - mean_vec                          # step 2
C = (Xc.T @ Xc) / (n - 1)                  # step 3
vals, vecs = np.linalg.eigh(C)             # step 4
idx = np.argsort(vals)[::-1]               # step 5
vals = vals[idx]
vecs = vecs[:, idx]
for j in range(5):                         # sign convention
    if vecs[np.argmax(np.abs(vecs[:, j])), j] < 0:
        vecs[:, j] = -vecs[:, j]
W = vecs[:, :2]                            # step 6
Z = Xc @ W                                 # step 7
total = vals.sum()
items.append(("eigenvalue_sum", total))
cum = 0.0
comp80 = None
for j in range(5):
    items.append((f"eigenvalue_{j+1}", vals[j]))
for j in range(5):
    items.append((f"explained_ratio_{j+1}", vals[j] / total))
for j in range(5):
    cum += vals[j] / total
    items.append((f"cumulative_ratio_{j+1}", cum))
    if comp80 is None and cum >= 0.8:
        comp80 = j + 1
items.append(("components_for_80pct", comp80))
for i in range(5):
    items.append((f"pc1_loading_X{i+1}", W[i, 0]))
for i in range(5):
    items.append((f"pc2_loading_X{i+1}", W[i, 1]))
for r in range(3):
    items.append((f"row{r+1}_pc1", Z[r, 0]))
    items.append((f"row{r+1}_pc2", Z[r, 1]))
for s in range(3):
    items.append((f"mean_pc1_segment_{seg_names[s]}", float(Z[seg_of == s, 0].mean())))

write_results("outputs/part3_results.txt", items)
for k, v in items:
    print(k, v)
