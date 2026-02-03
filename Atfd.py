import torch


def Atfd_torch(t, Tot_time, params):
    # t가 numpy float인 경우를 대비해 torch.tensor로 변환 (이미 텐서면 그대로 유지됨)
    t_tensor = torch.as_tensor(t, device="cuda", dtype=torch.float64)
    Tot_time_tensor = torch.as_tensor(Tot_time, device="cuda", dtype=torch.float64)

    t_center = Tot_time_tensor / 2

    # 이제 모든 연산이 Tensor 기반으로 돌아갑니다.
    phase_env = torch.pi * (t_tensor - t_center) / Tot_time_tensor
    envelope = torch.cos(phase_env) ** 4

    # params.A0와 params.w0는 이미 GPUStorage에서 텐서로 만들었으므로 OK
    At = params.A0 * torch.cos(params.w0 * (t_tensor - t_center)) * envelope

    return At