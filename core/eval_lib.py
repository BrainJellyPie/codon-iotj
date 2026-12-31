"""Access to the weights of a network."""
import numpy as np, torch, nets


def layers(m): return [p.detach().numpy().ravel().astype(float) for p in nets.weights(m)]
def put(m, ws):
    with torch.no_grad():
        for p, w in zip(nets.weights(m), ws): p.copy_(torch.from_numpy(np.ascontiguousarray(w)).view_as(p))
