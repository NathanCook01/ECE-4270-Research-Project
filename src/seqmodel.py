"""STRETCH GOAL 3 (requires PyTorch; not exercised by the synthetic tests).

Offline next-delta classifier in the spirit of Hashemi et al. (ICML 2018):
input = (PC id, last H deltas) as tokens, output = next delta among the V most
frequent deltas of the DEVELOPMENT benchmarks (+1 "other" class). Train on dev
benchmarks only; report top-1 accuracy on held-out benchmarks next to
delta_pred_acc. The gap estimates learnable structure the table predictor misses.
"""
import numpy as np


def build_vocab(deltas, V=1000):
    vals, cnt = np.unique(deltas, return_counts=True)
    top = vals[np.argsort(-cnt)[:V]]
    return {int(d): i for i, d in enumerate(top)}            # class V = "other"


def make_dataset(pcs, lines, vocab, pc_vocab, H=8):
    V = len(vocab)
    order = np.lexsort((np.arange(len(pcs)), pcs))           # group by PC, keep time order
    p, l = pcs[order], lines[order]
    d = np.diff(l, prepend=l[0])
    d[np.r_[True, p[1:] != p[:-1]]] = 0
    tok = np.array([vocab.get(int(x), V) for x in d])
    X, Y, P = [], [], []
    for i in range(H, len(tok)):
        if p[i - H] != p[i]:
            continue
        X.append(tok[i - H:i]); Y.append(tok[i]); P.append(pc_vocab.get(int(p[i]), 0))
    return np.array(X), np.array(Y), np.array(P)


def train_and_eval(Xtr, Ytr, Ptr, Xte, Yte, Pte, V, n_pc, epochs=3, dev="cpu"):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.e = nn.Embedding(V + 1, 64)
            self.pe = nn.Embedding(n_pc + 1, 16)
            self.rnn = nn.LSTM(64, 128, batch_first=True)
            self.o = nn.Linear(128 + 16, V + 1)

        def forward(self, x, pc):
            h, _ = self.rnn(self.e(x))
            return self.o(torch.cat([h[:, -1], self.pe(pc)], 1))

    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    T = lambda a: torch.as_tensor(a, dtype=torch.long, device=dev)
    for _ in range(epochs):
        perm = np.random.permutation(len(Xtr))
        for b in range(0, len(perm), 512):
            i = perm[b:b + 512]
            loss = nn.functional.cross_entropy(net(T(Xtr[i]), T(Ptr[i])), T(Ytr[i]))
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = net(T(Xte), T(Pte)).argmax(1).cpu().numpy()
    valid = Yte != V                                          # "other" never counts as correct
    return float(((pred == Yte) & valid).mean())
