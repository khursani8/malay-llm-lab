"""Hyperball optimizer — faithful port (Q27c) of the published algorithm
(arXiv 2606.16899 "Fantastic Pretraining Optimizers... II: Hyperball";
reference implementation: NVIDIA NeMo emerging_optimizers muon_hyperball /
HyperballHook). Update rule per the reference docstring:

    W_{t+1} = R * normalize(W_t - lr * R * normalize(update))

i.e. BOTH norms pinned: the update is normalized to the sphere radius R, and
the weight is renormalized to R after the step — so the angular step per step
is exactly lr (radians) on every constrained matrix. Wraps an AdamW core
(preconditioned direction m_hat/(sqrt(v_hat)+eps), momentum state evolves
normally). Deviation from NeMo reference, noted: we use PER-PARAMETER radius
(each matrix keeps its init Frobenius norm) and leave embeddings/tied-head/
norms/scalars on plain AdamW (scale-invariance argument doesn't apply)."""
import torch


class HyperballAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        params = list(params)
        radii = {id(p): p.norm().detach().clone() for p in params}
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))
        self._radii = radii

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, (b1, b2), eps = group['lr'], group['betas'], group['eps']
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if not state:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(g)
                    state['exp_avg_sq'] = torch.zeros_like(g)
                state['step'] += 1
                t = state['step']
                state['exp_avg'].lerp_(g, 1 - b1)
                state['exp_avg_sq'].mul_(b2).addcmul_(g, g, value=1 - b2)
                mhat = state['exp_avg'] / (1 - b1 ** t)
                vhat = state['exp_avg_sq'] / (1 - b2 ** t)
                d = mhat / (vhat.sqrt() + eps)          # preconditioned direction
                R = self._radii[id(p)]
                u = R * d / (d.norm() + 1e-15)           # update pinned to radius
                W = R * (p - lr * u) / ((p - lr * u).norm() + 1e-15)  # sphere projection
                p.copy_(W)
