import numpy as np
from helper import load, split, write_results, sig, bce, train_logistic, knn_predict, confusion, rates

X, y, value = load()
tr, te = split(y)
mu = X[tr].mean(axis=0)
sd = X[tr].std(axis=0, ddof=1)
Z = (X - mu) / sd                      # standardised with training statistics only
Xtr, ytr = Z[tr], y[tr]
Xte, yte = Z[te], y[te]
items = [("train_rows", len(tr)), ("train_positives", int(ytr.sum())),
         ("test_rows", len(te)), ("test_positives", int(yte.sum()))]

# 2.2 logistic from scratch
w, b, L = train_logistic(Xtr, ytr, eta=0.1, epochs=1000, record=(0, 1, 10, 100, 1000))
items += [("loss_epoch_0", L[0]), ("loss_epoch_1", L[1]), ("loss_epoch_10", L[10]),
          ("loss_epoch_100", L[100]), ("loss_epoch_1000", L[1000])]
for j in range(7):
    items.append((f"weight_X{j+1}", w[j]))
items += [("bias", b), ("test_bce", bce(sig(Xte @ w + b), yte))]

# 2.3 learning-rate effect
for eta in (0.01, 0.1, 1.0):
    _, _, Le = train_logistic(Xtr, ytr, eta=eta, epochs=200, record=(200,))
    items.append((f"loss_epoch_200_eta_{eta}", Le[200]))

# 2.4 odds ratios
for j in range(7):
    items.append((f"odds_ratio_X{j+1}", np.exp(w[j])))

# 2.5 evaluate at two thresholds on test rows
p_te = sig(Xte @ w + b)
for tau in (0.5, 0.3):
    pred = p_te >= tau
    tp, fp, tn, fn = confusion(pred, yte)
    acc, prec, rec, spec, f1 = rates(tp, fp, tn, fn)
    key = f"tau_{tau}"
    items += [(f"{key}_tp", tp), (f"{key}_fp", fp), (f"{key}_tn", tn), (f"{key}_fn", fn),
              (f"{key}_accuracy", acc), (f"{key}_precision", prec), (f"{key}_recall", rec),
              (f"{key}_f1", f1), (f"{key}_specificity", spec)]
items.append(("blind_accuracy", float(np.mean(yte == 0))))

# 2.6 threshold sweep
rows = ["tau,tp,fp,tn,fn,tpr,fpr"]
for k in range(1, 10):
    tau = k / 10
    tp, fp, tn, fn = confusion(p_te >= tau, yte)
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    rows.append(f"{tau:.1f},{tp},{fp},{tn},{fn},{tpr:.4f},{fpr:.4f}")
open("outputs/part2_thresholds.csv", "w").write("\n".join(rows) + "\n")

# 2.7 KNN with 5-fold CV on training rows
pos_in_train = np.arange(len(tr))
folds = pos_in_train % 5
cv_rows = ["K,mean_cv_f1"]
cv_score = {}
for K in range(1, 22, 2):
    f1s = []
    for f in range(5):
        ref = folds != f
        q = folds == f
        pred, _ = knn_predict(Xtr[ref], ytr[ref], Xtr[q], K)
        tp, fp, tn, fn = confusion(pred, ytr[q])
        f1s.append(rates(tp, fp, tn, fn)[4])
    cv_score[K] = float(np.mean(f1s))
    cv_rows.append(f"{K},{cv_score[K]:.4f}")
open("outputs/part2_knn_cv.csv", "w").write("\n".join(cv_rows) + "\n")
best_k = max(cv_score, key=lambda k: (cv_score[k], -k))
items.append(("knn_best_k", best_k))
kp, _ = knn_predict(Xtr, ytr, Xte, best_k)
tp, fp, tn, fn = confusion(kp, yte)
acc, prec, rec, spec, f1 = rates(tp, fp, tn, fn)
items += [("knn_tp", tp), ("knn_fp", fp), ("knn_tn", tn), ("knn_fn", fn),
          ("knn_accuracy", acc), ("knn_precision", prec), ("knn_recall", rec), ("knn_f1", f1)]

# 2.8 cost-based threshold on training rows
p_tr = sig(Xtr @ w + b)
best = None
for k in range(1, 20):
    tau = k / 20
    tp, fp, tn, fn = confusion(p_tr >= tau, ytr)
    cost = 50 * fp + 400 * fn
    if best is None or cost < best[1]:
        best = (tau, cost)
cost_tau, cost_train = best


def cost_at(tau):
    tp, fp, tn, fn = confusion(p_te >= tau, yte)
    return 50 * fp + 400 * fn


items += [("cost_tau", cost_tau), ("cost_train_at_tau", cost_train),
          ("cost_test_at_tau", cost_at(cost_tau)), ("cost_test_at_0.5", cost_at(0.5)),
          ("cost_test_flag_nobody", 400 * int(yte.sum()))]

write_results("outputs/part2_results.txt", items)
for k, v in items:
    print(k, v)
print("cv", cv_score)
