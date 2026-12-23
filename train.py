import random
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score

from data import load_data
from model import GL_DiffBN
from utils import get_evaluation_results


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args, device, seed, split_seed):
    set_seed(seed)
    feature_list, labels, idx_train, idx_val, idx_test = load_data(
        args, device, split_seed)
    idx_train = [int(i) for i in idx_train]
    idx_val = [int(i) for i in idx_val]
    idx_test = [int(i) for i in idx_test]

    num_view = len(feature_list)
    num_classes = int(labels.max().item()) + 1
    input_dims = [feature_list[v].shape[2] for v in range(num_view)]

    model = GL_DiffBN(input_dims, args.hidden_channels, num_classes,
                      num_view, args).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5)

    best_acc, best_state, best_epoch = -1.0, None, 0
    begin = time.time()
    for epoch in range(args.num_epoch):
        model.train()
        outputs = []
        for i in idx_train:
            x = [feature_list[v][i] for v in range(num_view)]
            outputs.append(model(x).mean(dim=0))
        outputs = torch.stack(outputs)
        loss = criterion(outputs, labels[idx_train])

        optimizer.zero_grad()
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = []
            for j in idx_val:
                x = [feature_list[v][j] for v in range(num_view)]
                val_out.append(model(x).mean(dim=0))
            val_out = torch.stack(val_out)
            val_pred = val_out.argmax(1).cpu().numpy()
            val_acc = accuracy_score(labels[idx_val].cpu().numpy(), val_pred)

        # FIX: snapshot the tensors, not just the dict.
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        scheduler.step(val_acc)

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        test_out = []
        for j in idx_test:
            x = [feature_list[v][j] for v in range(num_view)]
            test_out.append(model(x).mean(dim=0))
        test_out = torch.stack(test_out)
        prob = torch.softmax(test_out, dim=1).cpu().numpy()
        pred = test_out.argmax(1).cpu().numpy()
        y_true = labels[idx_test].cpu().numpy()

    acc, precision, recall, f1, auc, spe, sen = get_evaluation_results(
        y_true, pred, prob)
    return {
        "acc": float(acc), "precision": float(precision), "recall": float(recall),
        "f1": float(f1), "auc": float(auc), "spe": float(spe), "sen": float(sen),
        "best_val_acc": float(best_acc), "best_epoch": int(best_epoch),
        "seconds": float(time.time() - begin),
        "dim_ts": int(input_dims[0]), "dim_fc": int(input_dims[1]),
    }
