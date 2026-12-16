import math
import numpy as np
from helper import load, split, write_results, sig, train_logistic, knn_predict, confusion, rates

X, y, value = load()
tr, te = split(y)
items = []

# ---------- 4.1 splits on training rows (original units) ----------
Xt, yt = X[tr], y[tr]
N = len(yt)


def H(pos, n):
    if n == 0:
        return 0.0
    out = 0.0
    for c in (pos / n, 1 - pos / n):
        if c > 0:
            out -= c * math.log2(c)
    return out


def G(pos, n):
    if n == 0:
        return 0.0
    p = pos / n
    return 1 - p * p - (1 - p) ** 2


root_pos = int(yt.sum())
root_entropy = H(root_pos, N)
root_gini = G(root_pos, N)
items += [("root_entropy", root_entropy), ("root_gini", root_gini)]

conds = {
    "S1": Xt[:, 5] == 1,        # X6 = 1
    "S2": Xt[:, 6] == 1,        # X7 = 1
    "S3": Xt[:, 2] > 0.5,       # X3 > 0.5
    "S4": Xt[:, 0] <= 24,       # X1 <= 24
}
split_rows = ["split,n_yes,positives_yes,n_no,positives_no,info_gain,gini_gain"]
ig, gg = {}, {}
side_rate = {}
for name, c in conds.items():
    ny, nn = int(c.sum()), int((~c).sum())
    py, pn = int(yt[c].sum()), int(yt[~c].sum())
    ig[name] = root_entropy - (ny / N) * H(py, ny) - (nn / N) * H(pn, nn)
    gg[name] = root_gini - (ny / N) * G(py, ny) - (nn / N) * G(pn, nn)
    side_rate[name] = (py / ny if ny else 0.0, pn / nn if nn else 0.0)
    split_rows.append(f"{name},{ny},{py},{nn},{pn},{ig[name]:.4f},{gg[name]:.4f}")
open("outputs/part4_splits.csv", "w").write("\n".join(split_rows) + "\n")
best_ig = max(ig, key=lambda k: ig[k])
best_gg = max(gg, key=lambda k: gg[k])
items += [("best_split_by_info_gain", best_ig), ("best_split_by_gini_gain", best_gg)]

# ---------- 4.2 stump and voting ----------
rate_yes, rate_no = side_rate[best_ig]
items += [("stump_rate_yes", rate_yes), ("stump_rate_no", rate_no)]

cond_fn = {"S1": lambda A: A[:, 5] == 1, "S2": lambda A: A[:, 6] == 1,
                      "S3": lambda A: A[:, 2] > 0.5, "S4": lambda A: A[:, 0] <= 24}
Xte, yte = X[te], y[te]
side_te = cond_fn[best_ig](Xte)
p_stump = np.where(side_te, rate_yes, rate_no)

# logistic (Part 2 model, recomputed with the same training-only standardisation)
mu = Xt.mean(axis=0)
sd = Xt.std(axis=0, ddof=1)
Ztr, Zte = (Xt - mu) / sd, (Xte - mu) / sd
w, b, _ = train_logistic(Ztr, yt, eta=0.1, epochs=1000)
p_log = sig(Zte @ w + b)
pred_log = (p_log >= 0.3).astype(int)

# knn with the K chosen in Part 2 (read from its committed CV output)
cv = [line.split(",") for line in open("outputs/part2_knn_cv.csv").read().strip().split("\n")[1:]]
bestK, bestS = None, -1.0
for k, s in cv:
    k, s = int(k), float(s)
    if s > bestS:
        bestK, bestS = k, s
pred_knn, share_knn = knn_predict(Ztr, yt, Zte, bestK)

pred_stump = (p_stump >= 0.3).astype(int)
hard = ((pred_log + pred_knn + pred_stump) >= 2).astype(int)
soft_p = (p_log + share_knn + p_stump) / 3
soft = (soft_p >= 0.3).astype(int)

vote_rows = ["model,tp,fp,tn,fn,precision,recall,f1"]
for name, pr in [("logistic", pred_log), ("knn", pred_knn), ("stump", pred_stump),
                 ("hard_vote", hard), ("soft_vote", soft)]:
    tp, fp, tn, fn = confusion(pr, yte)
    _, prec, rec, _, f1 = rates(tp, fp, tn, fn)
    vote_rows.append(f"{name},{tp},{fp},{tn},{fn},{prec:.4f},{rec:.4f},{f1:.4f}")
open("outputs/part4_voting.csv", "w").write("\n".join(vote_rows) + "\n")

# ---------- 4.3 AdaBoost by hand ----------
yb = np.array([1, 1, 1, -1, -1, -1, 1, -1])
h1 = np.array([1, 1, -1, -1, -1, -1, -1, -1])
h2 = np.array([-1, 1, 1, -1, 1, -1, 1, -1])


def boost_round(wts, h):
    err = float(np.sum(wts[h != yb]))
    alpha = 0.5 * math.log((1 - err) / err)
    unnorm = wts * np.exp(-alpha * yb * h)
    return err, alpha, unnorm, unnorm / unnorm.sum()


w0 = np.full(8, 1 / 8)
e1, a1, u1, w1 = boost_round(w0, h1)
e2, a2, u2, w2 = boost_round(w1, h2)
ada_rows = ["round,point,weight_before,weight_unnormalised,weight_after"]
for i in range(8):
    ada_rows.append(f"1,{i+1},{w0[i]:.4f},{u1[i]:.4f},{w1[i]:.4f}")
for i in range(8):
    ada_rows.append(f"2,{i+1},{w1[i]:.4f},{u2[i]:.4f},{w2[i]:.4f}")
open("outputs/part4_adaboost.csv", "w").write("\n".join(ada_rows) + "\n")
ens = np.sign(a1 * h1 + a2 * h2)
ens_acc = float(np.mean(ens == yb))
items += [("round1_error", e1), ("round1_alpha", a1), ("round2_error", e2), ("round2_alpha", a2),
          ("ensemble_accuracy", ens_acc)]
misclassified_w = float(w1[h1 != yb].sum())
items.append(("misclassified_weight_after_round1", misclassified_w))

# ---------- 4.4 out-of-bag ----------
items.append(("oob_fraction", (1 - 1 / 560) ** 560))

# ---------- 4.5 architectures (counts only) ----------
def conv_out(i, f, p, s):
    return (i - f + 2 * p) // s + 1

# Model A option 1: MLP 784 -> 16 -> 16 -> 10
mlp = [("mlp_hidden1", 784 * 16 + 16), ("mlp_hidden2", 16 * 16 + 16), ("mlp_output", 16 * 10 + 10)]
# Model A option 2: CNN
s1 = conv_out(28, 5, 2, 1)            # 28
p1 = conv_out(s1, 2, 0, 2)            # 14 (pool)
s2 = conv_out(p1, 5, 0, 1)            # 10
p2 = conv_out(s2, 2, 0, 2)            # 5 (pool)
flat = p2 * p2 * 16                   # 400
cnn = [("cnn_conv1", 5 * 5 * 1 * 6 + 6), ("cnn_conv2", 5 * 5 * 6 * 16 + 16),
       ("cnn_dense1", flat * 32 + 32), ("cnn_dense2", 32 * 10 + 10)]
mlp_total = sum(v for _, v in mlp)
cnn_total = sum(v for _, v in cnn)
fc_params = 128 * 128 * 3 * 1024 + 1024
conv_params = 3 * 3 * 3 * 64 + 64
# Model B RNN: input 64, hidden 128, output 16
W_xh, W_hh, W_hy, b_h, b_y = 128 * 64, 128 * 128, 16 * 128, 128, 16
rnn_total = W_xh + W_hh + W_hy + b_h + b_y

items += [("mlp_total", mlp_total), ("cnn_total", cnn_total), ("fc_layer_params", fc_params),
          ("conv_layer_params", conv_params), ("rnn_total", rnn_total),
          ("rnn_W_xh", W_xh), ("rnn_W_hh", W_hh), ("rnn_W_hy", W_hy),
          ("cnn_conv1_output", f"{s1}x{s1}x6"), ("cnn_conv2_output", f"{s2}x{s2}x16")]

arch = ["layer,parameters"] + [f"{n},{v}" for n, v in mlp + cnn]
open("outputs/part4_architecture.csv", "w").write("\n".join(arch) + "\n")

write_results("outputs/part4_results.txt", items)
for k, v in items:
    print(k, v)
print("best K", bestK, "bestS", bestS)
