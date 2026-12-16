import time
import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def solve_burgers_fd(
    nx: int = 128, nt: int = 100, t_max: float = 0.5, nu: float = 0.02 / np.pi) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simple finite-difference reference solver for u_t + u u_x = nu u_xx on [-1, 1]."""
    x = np.linspace(-1.0, 1.0, nx)
    t = np.linspace(0.0, t_max, nt)
    dx = x[1] - x[0]
    dt = t[1] - t[0]

    # CFL safety check for explicit diffusion + advection
    max_u = 1.0
    if dt > 0.25 * dx * dx / max(nu, 1e-6) or dt > 0.25 * dx / max_u:
        substeps = max(
            1,
            int(
                np.ceil(
                    max(
                        dt / (0.2 * dx * dx / max(nu, 1e-6)),
                        dt / (0.2 * dx / max_u),
                    )
                )
            ),
        )
    else:
        substeps = 1

    h = dt / substeps
    u = np.zeros((nt, nx), dtype=np.float32)
    curr = -np.sin(np.pi * x).astype(np.float64)
    curr[0] = 0.0
    curr[-1] = 0.0
    u[0] = curr.astype(np.float32)

    for n in range(nt - 1):
        for _ in range(substeps):
            nxt = curr.copy()
            u_center = curr[1:-1]
            # Upwind-style advection + central second derivative
            du_dx_fwd = (curr[2:] - curr[1:-1]) / dx
            du_dx_bwd = (curr[1:-1] - curr[:-2]) / dx
            adv = np.where(u_center >= 0.0, u_center * du_dx_bwd, u_center * du_dx_fwd)
            diff = nu * (curr[2:] - 2.0 * curr[1:-1] + curr[:-2]) / (dx * dx)
            nxt[1:-1] = curr[1:-1] + h * (-adv + diff)
            nxt[0] = 0.0
            nxt[-1] = 0.0
            curr = nxt
        u[n + 1] = curr.astype(np.float32)

    return t.astype(np.float32), x.astype(np.float32), u


# Standard Fano-plane octonion multiplication table for (e_i * e_j):
# Indices 0..7 represent [1, e1, e2, e3, e4, e5, e6, e7].
# Entry (sign, target_idx) means e_i * e_j = sign * e_{target_idx}.
OCTONION_TABLE: list[list[tuple[float, int]]] = [
    [(1.0, 0), (1.0, 1), (1.0, 2), (1.0, 3), (1.0, 4), (1.0, 5), (1.0, 6), (1.0, 7)],
    [(1.0, 1), (-1.0, 0), (1.0, 3), (-1.0, 2), (1.0, 5), (-1.0, 4), (-1.0, 7), (1.0, 6)],
    [(1.0, 2), (-1.0, 3), (-1.0, 0), (1.0, 1), (1.0, 6), (1.0, 7), (-1.0, 4), (-1.0, 5)],
    [(1.0, 3), (1.0, 2), (-1.0, 1), (-1.0, 0), (1.0, 7), (-1.0, 6), (1.0, 5), (-1.0, 4)],
    [(1.0, 4), (-1.0, 5), (-1.0, 6), (-1.0, 7), (-1.0, 0), (1.0, 1), (1.0, 2), (1.0, 3)],
    [(1.0, 5), (1.0, 4), (-1.0, 7), (1.0, 6), (-1.0, 1), (-1.0, 0), (-1.0, 3), (1.0, 2)],
    [(1.0, 6), (1.0, 7), (1.0, 4), (-1.0, 5), (-1.0, 2), (1.0, 3), (-1.0, 0), (-1.0, 1)],
    [(1.0, 7), (-1.0, 6), (1.0, 5), (1.0, 4), (-1.0, 3), (-1.0, 2), (1.0, 1), (-1.0, 0)],
]


def octonion_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply two tensors whose last dimension is 8: (..., 8) * (..., 8) -> (..., 8)."""
    out = []
    for k in range(8):
        acc = 0.0
        for i in range(8):
            for j in range(8):
                sign, target = OCTONION_TABLE[i][j]
                if target == k:
                    term = sign * a[..., i] * b[..., j]
                    acc = term if isinstance(acc, float) else acc + term
        if isinstance(acc, float):
            acc = torch.zeros_like(a[..., 0])
        out.append(acc)
    return torch.stack(out, dim=-1)


class OctonionLinear(nn.Module):
    """Compact octonion linear layer over blocks of 8 channels.

    Input shape:  (..., in_oct, 8)
    Output shape: (..., out_oct, 8)
    Uses out_oct * in_oct octonions (8 real scalars each) instead of (8*out_oct)*(8*in_oct).
    """

    def __init__(self, in_oct: int, out_oct: int) -> None:
        super().__init__()
        self.in_oct = in_oct
        self.out_oct = out_oct
        scale = (8.0 * in_oct) ** -0.5
        self.weight = nn.Parameter(torch.randn(out_oct, in_oct, 8) * scale)
        self.bias = nn.Parameter(torch.zeros(out_oct, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, in_oct, 8) -> expand to (N, 1, in_oct, 8)
        # w: (out_oct, in_oct, 8) -> expand to (1, out_oct, in_oct, 8)
        prod = octonion_mul(x.unsqueeze(1), self.weight.unsqueeze(0))
        return prod.sum(dim=2) + self.bias.unsqueeze(0)


class DataOnlyMLP(nn.Module):
    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([t, x], dim=-1)
        return self.net(inp)


class OctonionPINN(nn.Module):
    """Compact structured surrogate using an 8-channel octonion layer."""

    def __init__(self, hidden_oct: int = 3) -> None:
        super().__init__()
        self.lift = nn.Linear(2, 8)
        self.oct_layer = OctonionLinear(in_oct=1, out_oct=hidden_oct)
        self.act = nn.Tanh()
        self.head = nn.Linear(hidden_oct * 8, 1)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(torch.cat([t, x], dim=-1)).unsqueeze(1)  # (N, 1, 8)
        h = self.act(self.oct_layer(h)).flatten(start_dim=1)  # (N, hidden_oct * 8)
        return self.head(h)


def pde_residual(
    model: nn.Module, t: torch.Tensor, x: torch.Tensor, nu: float
) -> torch.Tensor:
    """Compute r = u_t + u * u_x - nu * u_xx using autograd."""
    t_req = t.detach().requires_grad_(True)
    x_req = x.detach().requires_grad_(True)
    u = model(t_req, x_req)

    grad_u = torch.autograd.grad(
        u,
        [t_req, x_req],
        grad_outputs=torch.ones_like(u),
        create_graph=True,
    )
    u_t, u_x = grad_u[0], grad_u[1]
    u_xx = torch.autograd.grad(
        u_x,
        x_req,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True,
    )[0]

    return u_t + u * u_x - nu * u_xx


def relative_l2_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    num = torch.linalg.norm((pred - target).reshape(-1), ord=2)
    den = torch.linalg.norm(target.reshape(-1), ord=2).clamp_min(1e-12)
    return (num / den).item()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_and_eval(
    name: str,
    model: nn.Module,
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    u_data: torch.Tensor,
    t_col: torch.Tensor,
    x_col: torch.Tensor,
    t_eval: torch.Tensor,
    x_eval: torch.Tensor,
    u_eval: torch.Tensor,
    nu: float,
    use_physics: bool,
    lambda_pde: float = 1e-2,
    epochs: int = 800,
    lr: float = 3e-3,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float | int]:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    start = time.perf_counter()
    for _ in range(epochs):
        optimizer.zero_grad()
        u_pred = model(t_data, x_data)
        loss_data = nn.functional.mse_loss(u_pred, u_data)

        if use_physics:
            res = pde_residual(model, t_col, x_col, nu)
            loss_pde = torch.mean(res ** 2)
            loss = loss_data + lambda_pde * loss_pde
        else:
            loss = loss_data

        loss.backward()
        optimizer.step()

    elapsed_s = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        u_test_pred = model(t_eval, x_eval)
        rel_l2 = relative_l2_error(u_test_pred, u_eval)

    res_eval = pde_residual(model, t_eval, x_eval, nu)
    pde_mse = torch.mean(res_eval ** 2).item()

    return {
        "model": name,
        "params": count_params(model),
        "rel_l2": rel_l2,
        "pde_mse": pde_mse,
        "train_sec": elapsed_s,
    }


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nu = 0.02 / np.pi

    t_grid, x_grid, u_grid = solve_burgers_fd(nx=128, nt=100, t_max=0.5, nu=nu)
    T_mesh, X_mesh = np.meshgrid(t_grid, x_grid, indexing="ij")

    t_all = torch.tensor(T_mesh.reshape(-1, 1), dtype=torch.float32, device=device)
    x_all = torch.tensor(X_mesh.reshape(-1, 1), dtype=torch.float32, device=device)
    u_all = torch.tensor(u_grid.reshape(-1, 1), dtype=torch.float32, device=device)

    # Sparse supervised training points + interior/domain collocation points
    n_total = t_all.shape[0]
    perm = torch.randperm(n_total, device=device)
    n_train = 400
    train_idx = perm[:n_train]

    t_data, x_data, u_data = t_all[train_idx], x_all[train_idx], u_all[train_idx]

    n_col = 1000
    t_col = torch.rand(n_col, 1, device=device) * float(t_grid[-1])
    x_col = torch.rand(n_col, 1, device=device) * 2.0 - 1.0

    # Evaluate on full grid
    t_eval, x_eval, u_eval = t_all, x_all, u_all

    experiments = [
        ("DataOnlyMLP", DataOnlyMLP(hidden_dim=24), False),
        ("PINNBaseline", DataOnlyMLP(hidden_dim=24), True),
        ("OctonionPINN", OctonionPINN(hidden_oct=3), True),
    ]

    results = []
    for name, model, use_phys in experiments:
        set_seed(42)
        metrics = train_and_eval(
            name=name,
            model=model,
            t_data=t_data,
            x_data=x_data,
            u_data=u_data,
            t_col=t_col,
            x_col=x_col,
            t_eval=t_eval,
            x_eval=x_eval,
            u_eval=u_eval,
            nu=nu,
            use_physics=use_phys,
            lambda_pde=1e-2,
            epochs=800,
            lr=3e-3,
            device=device,
        )
        results.append(metrics)

    print(f"{'Model':<15} {'Params':>7} {'Rel L2':>12} {'PDE MSE':>14} {'Time (s)':>10}")
    print("-" * 62)
    for r in results:
        print(
            f"{r['model']:<15} {r['params']:>7} "
            f"{r['rel_l2']:>12.5e} {r['pde_mse']:>14.5e} {r['train_sec']:>10.2f}"
        )


if __name__ == "__main__":
    main()
