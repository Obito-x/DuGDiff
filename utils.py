import numpy as np
from sklearn import metrics


def get_evaluation_results(labels_true, labels_pred, labels_prob=None):
    acc = metrics.accuracy_score(labels_true, labels_pred)
    precision = metrics.precision_score(labels_true, labels_pred,
                                        average="macro", zero_division=0)
    recall = metrics.recall_score(labels_true, labels_pred,
                                  average="macro", zero_division=0)
    f1 = metrics.f1_score(labels_true, labels_pred,
                          average="macro", zero_division=0)

    auc = None
    if labels_prob is not None:
        try:
            if labels_prob.shape[1] == 2:
                auc = metrics.roc_auc_score(labels_true, labels_prob[:, 1])
            else:
                auc = metrics.roc_auc_score(
                    labels_true, labels_prob, multi_class="ovr", average="macro")
        except ValueError:
            auc = float("nan")

    n_classes = len(np.unique(labels_true))
    if n_classes == 2:
        tn, fp, fn, tp = metrics.confusion_matrix(
            labels_true, labels_pred, labels=[0, 1]).ravel()
        spe = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
        sen = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    else:
        cm = metrics.confusion_matrix(labels_true, labels_pred,
                                      labels=list(range(n_classes)))
        total = cm.sum()
        spes, sens = [], []
        for c in range(n_classes):
            tp = cm[c, c]
            fn = cm[c, :].sum() - tp
            fp = cm[:, c].sum() - tp
            tn = total - tp - fn - fp
            if tn + fp > 0:
                spes.append(tn / (tn + fp))
            if tp + fn > 0:
                sens.append(tp / (tp + fn))
        spe = float(np.mean(spes)) if spes else float("nan")
        sen = float(np.mean(sens)) if sens else float("nan")

    return acc, precision, recall, f1, auc, spe, sen
