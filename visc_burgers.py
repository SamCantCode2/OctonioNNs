import time
import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def solve_burgers_fd(
    nx: int = 128, nt: int = 200, t_max: float = 1.0, nu: float = 0.02 / np.pi
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finite-difference reference solver for u_t + u u_x = nu u_xx on [-1, 1]."""
    x = np.linspace(-1.0, 1.0, nx)
    t = np.linspace(0.0, t_max, nt)
    dx = x[1] - x[0]
    dt = t[1] - t[0]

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
    def __init__(self, in_oct: int, out_oct: int) -> None:
        super().__init__()
        self.in_oct = in_oct
        self.out_oct = out_oct
        scale = (8.0 * in_oct) ** -0.5
        self.weight = nn.Parameter(torch.randn(out_oct, in_oct, 8) * scale)
        self.bias = nn.Parameter(torch.zeros(out_oct, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prod = octonion_mul(x.unsqueeze(1), self.weight.unsqueeze(0))
        return prod.sum(dim=2) + self.bias.unsqueeze(0)


class FourierFeatures(nn.Module):
    """Deterministic multi-scale Fourier lifting for (t, x) -> [t, x, sin/cos harmonics]."""

    def __init__(self, freqs: tuple[float, ...] = (1.0, 2.0, 4.0)) -> None:
        super().__init__()
        self.register_buffer("freqs", torch.tensor(freqs, dtype=torch.float32))

    @property
    def out_dim(self) -> int:
        return 2 + 4 * len(self.freqs)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        coords = torch.cat([t, x], dim=-1)  # (N, 2)
        phases = coords.unsqueeze(-1) * self.freqs * np.pi  # (N, 2, F)
        feats = torch.cat([phases.sin(), phases.cos()], dim=-1).flatten(start_dim=1)
        return torch.cat([coords, feats], dim=-1)


class DataOnlyMLP(nn.Module):
    def __init__(self, hidden_dim: int = 24, freqs: tuple[float, ...] = (1.0, 2.0, 4.0)) -> None:
        super().__init__()
        self.feat = FourierFeatures(freqs)
        self.net = nn.Sequential(
            nn.Linear(self.feat.out_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.feat(t, x))


class OctonionPINN(nn.Module):
    def __init__(self, hidden_oct: int = 3, freqs: tuple[float, ...] = (1.0, 2.0, 4.0)) -> None:
        super().__init__()
        self.feat = FourierFeatures(freqs)
        self.lift = nn.Linear(self.feat.out_dim, 8)
        self.oct_layer = OctonionLinear(in_oct=1, out_oct=hidden_oct)
        self.act = nn.Tanh()
        self.head = nn.Linear(hidden_oct * 8, 1)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(self.feat(t, x)).unsqueeze(1)
        h = self.act(self.oct_layer(h)).flatten(start_dim=1)
        return self.head(h)


def pde_residual(
    model: nn.Module, t: torch.Tensor, x: torch.Tensor, nu: float
) -> torch.Tensor:
    t_req = t.detach().requires_grad_(True)
    x_req = x.detach().requires_grad_(True)
    u = model(t_req, x_req)

    grad_u = torch.autograd.grad(
        u, [t_req, x_req], grad_outputs=torch.ones_like(u), create_graph=True
    )
    u_t, u_x = grad_u[0], grad_u[1]
    u_xx = torch.autograd.grad(
        u_x, x_req, grad_outputs=torch.ones_like(u_x), create_graph=True
    )[0]
    return u_t + u * u_x - nu * u_xx


def ic_bc_loss(
    model: nn.Module,
    t_ic: torch.Tensor,
    x_ic: torch.Tensor,
    u_ic: torch.Tensor,
    t_bc: torch.Tensor,
    x_bc: torch.Tensor,
) -> torch.Tensor:
    loss_ic = nn.functional.mse_loss(model(t_ic, x_ic), u_ic)
    loss_bc = nn.functional.mse_loss(model(t_bc, x_bc), torch.zeros_like(x_bc))
    return loss_ic + loss_bc


def relative_l2_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    num = torch.linalg.norm((pred - target).reshape(-1), ord=2)
    den = torch.linalg.norm(target.reshape(-1), ord=2).clamp_min(1e-12)
    return (num / den).item()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def lambda_pde_schedule(
    epoch: int, total_epochs: int, max_weight: float = 1e-2, warmup_frac: float = 0.25
) -> float:
    warmup_epochs = max(1, int(total_epochs * warmup_frac))
    if epoch >= warmup_epochs:
        return max_weight
    return max_weight * (epoch + 1) / warmup_epochs


def evaluate_window(
    model: nn.Module,
    t_eval: torch.Tensor,
    x_eval: torch.Tensor,
    u_eval: torch.Tensor,
    nu: float,
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        rel_l2 = relative_l2_error(model(t_eval, x_eval), u_eval)
    pde_mse = torch.mean(pde_residual(model, t_eval, x_eval, nu) ** 2).item()
    return rel_l2, pde_mse


def train_and_eval(
    name: str,
    model: nn.Module,
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    u_data: torch.Tensor,
    ic_bc: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    t_col: torch.Tensor,
    x_col: torch.Tensor,
    eval_seen: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    eval_future: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    nu: float,
    use_physics: bool,
    lambda_bc: float = 10.0,
    lambda_pde_max: float = 1e-2,
    epochs: int = 1500,
    lr_max: float = 3e-3,
    lr_min: float = 1e-4,
    log_every: int = 300,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float | int | str]:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_max)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr_min
    )
    t_ic, x_ic, u_ic, t_bc, x_bc = ic_bc

    start = time.perf_counter()
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss_data = nn.functional.mse_loss(model(t_data, x_data), u_data)
        loss_icbc = ic_bc_loss(model, t_ic, x_ic, u_ic, t_bc, x_bc)

        if use_physics:
            w_pde = lambda_pde_schedule(epoch, epochs, max_weight=lambda_pde_max)
            loss_pde = torch.mean(pde_residual(model, t_col, x_col, nu) ** 2)
            loss = loss_data + lambda_bc * loss_icbc + w_pde * loss_pde
        else:
            w_pde = 0.0
            loss_pde = torch.tensor(0.0, device=device)
            loss = loss_data + lambda_bc * loss_icbc

        loss.backward()
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % log_every == 0 or epoch == 0:
            print(
                f"[{name:<12}] ep {epoch+1:4d}/{epochs} | "
                f"data={loss_data.item():.3e} ic_bc={loss_icbc.item():.3e} "
                f"pde={loss_pde.item():.3e} w_pde={w_pde:.1e}"
            )

    elapsed_s = time.perf_counter() - start
    seen_l2, seen_pde = evaluate_window(model, *eval_seen, nu)
    fut_l2, fut_pde = evaluate_window(model, *eval_future, nu)

    return {
        "model": name,
        "params": count_params(model),
        "seen_l2": seen_l2,
        "fut_l2": fut_l2,
        "seen_pde": seen_pde,
        "fut_pde": fut_pde,
        "train_sec": elapsed_s,
    }


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nu = 0.02 / np.pi
    t_split = 0.5
    t_max = 1.0

    t_grid, x_grid, u_grid = solve_burgers_fd(nx=128, nt=200, t_max=t_max, nu=nu)
    T_mesh, X_mesh = np.meshgrid(t_grid, x_grid, indexing="ij")

    t_all = torch.tensor(T_mesh.reshape(-1, 1), dtype=torch.float32, device=device)
    x_all = torch.tensor(X_mesh.reshape(-1, 1), dtype=torch.float32, device=device)
    u_all = torch.tensor(u_grid.reshape(-1, 1), dtype=torch.float32, device=device)

    seen_mask = (t_all <= t_split).squeeze(-1)
    future_mask = (t_all > t_split).squeeze(-1)

    t_seen, x_seen, u_seen = t_all[seen_mask], x_all[seen_mask], u_all[seen_mask]
    t_fut, x_fut, u_fut = t_all[future_mask], x_all[future_mask], u_all[future_mask]

    perm = torch.randperm(t_seen.shape[0], device=device)
    n_train = 500
    train_idx = perm[:n_train]
    t_data, x_data, u_data = t_seen[train_idx], x_seen[train_idx], u_seen[train_idx]

    # Explicit IC (t=0) and BC (x=-1, x=+1) points
    x_ic = torch.linspace(-1.0, 1.0, 128, device=device).unsqueeze(-1)
    t_ic = torch.zeros_like(x_ic)
    u_ic = -torch.sin(np.pi * x_ic)

    t_bc_half = torch.linspace(0.0, t_max, 128, device=device).unsqueeze(-1)
    t_bc = torch.cat([t_bc_half, t_bc_half], dim=0)
    x_bc = torch.cat(
        [-torch.ones_like(t_bc_half), torch.ones_like(t_bc_half)], dim=0
    )

    n_col = 1500
    t_col = torch.rand(n_col, 1, device=device) * t_max
    x_col = torch.rand(n_col, 1, device=device) * 2.0 - 1.0

    freqs = (1.0, 2.0, 4.0)
    experiments = [
        ("DataOnlyMLP", DataOnlyMLP(hidden_dim=24, freqs=freqs), False),
        ("PINNBaseline", DataOnlyMLP(hidden_dim=24, freqs=freqs), True),
        ("OctonionPINN", OctonionPINN(hidden_oct=3, freqs=freqs), True),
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
            ic_bc=(t_ic, x_ic, u_ic, t_bc, x_bc),
            t_col=t_col,
            x_col=x_col,
            eval_seen=(t_seen, x_seen, u_seen),
            eval_future=(t_fut, x_fut, u_fut),
            nu=nu,
            use_physics=use_phys,
            lambda_bc=10.0,
            lambda_pde_max=1e-2,
            epochs=1500,
            lr_max=3e-3,
            lr_min=1e-4,
            log_every=300,
            device=device,
        )
        results.append(metrics)

    print(
        f"\n{'Model':<14} {'Params':>7} {'Seen L2':>11} {'Fut L2':>11} "
        f"{'Seen PDE':>11} {'Fut PDE':>11} {'Time(s)':>8}"
    )
    print("-" * 79)
    for r in results:
        print(
            f"{r['model']:<14} {r['params']:>7} "
            f"{r['seen_l2']:>11.3e} {r['fut_l2']:>11.3e} "
            f"{r['seen_pde']:>11.3e} {r['fut_pde']:>11.3e} {r['train_sec']:>8.2f}"
        )


if __name__ == "__main__":
    main()