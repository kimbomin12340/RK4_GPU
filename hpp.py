import torch

def hpp_torch(d_vec, params):
    # d_vec shape: (n_hop, norb, norb, 3)
    dx = d_vec[..., 0]
    dy = d_vec[..., 1]
    dz = d_vec[..., 2]

    # 거리 계산
    d = torch.norm(d_vec, dim=-1)

    # 0으로 나누기 방지 (Safe division)
    d_safe = torch.where(d < 1e-12, torch.tensor(1.0, device=d.device, dtype=d.dtype), d)

    # Slater-Koster Pi & Sigma terms
    # params.v_pppi_0 등은 미리 GPU 텐서로 변환되어 있어야 함
    term_pi = -params.v_pppi_0 * torch.exp(-(d - params.a_0) / params.dlt_0) * (1.0 - (dz / d_safe)**2)
    term_sgm = -params.v_ppsgm_0 * torch.exp(-(d - params.d_0) / params.dlt_0) * (dz / d_safe)**2

    hop = term_pi + term_sgm

    # Self-hopping(거리=0) 또는 너무 가까운 경우 0 처리
    hop = torch.where(d < params.delta, torch.tensor(0.0, device=d.device, dtype=d.dtype), hop)

    return hop