import torch
import numpy as np


def convert_to_gpu(cpu_params):
    """
    기존 CPU 기반 PhysicsParams를 받아서
    계산에 필요한 모든 항목을 GPU 텐서로 변환합니다.
    """
    device = torch.device("cuda")

    # 텐서로 바꿀 항목들 (복소수는 complex128, 실수는 float64 권장)
    # 1. 벡터 및 행렬 데이터
    atom_pos_gpu = torch.from_numpy(cpu_params.atom_pos).to(device, dtype=torch.float64)
    U_gpu = torch.from_numpy(cpu_params.U).to(device, dtype=torch.float64)
    b_1_gpu = torch.from_numpy(cpu_params.b_1).to(device, dtype=torch.float64)
    b_2_gpu = torch.from_numpy(cpu_params.b_2).to(device, dtype=torch.float64)

    # 2. 스칼라 파라미터들 (계산 속도를 위해 텐서화)
    # genhk, hpp 함수 내에서 GPU 연산이 끊기지 않게 합니다.
    params_dict = {
        'atom_pos': atom_pos_gpu,
        'U': U_gpu,
        'b_1': b_1_gpu,
        'b_2': b_2_gpu,
        'norb': cpu_params.norb,
        'cutoff': torch.tensor(cpu_params.cutoff, device=device, dtype=torch.float64),
        'delta': torch.tensor(cpu_params.delta, device=device, dtype=torch.float64),
        'v_pppi_0': torch.tensor(cpu_params.v_pppi_0, device=device, dtype=torch.float64),
        'v_ppsgm_0': torch.tensor(cpu_params.v_ppsgm_0, device=device, dtype=torch.float64),
        'dlt_0': torch.tensor(cpu_params.dlt_0, device=device, dtype=torch.float64),
        'a_0': torch.tensor(cpu_params.a_0, device=device, dtype=torch.float64),
        'd_0': torch.tensor(cpu_params.d_0, device=device, dtype=torch.float64),
        'kB_au': torch.tensor(cpu_params.kB_au, device=device, dtype=torch.float64),
        'Temper': torch.tensor(cpu_params.Temper, device=device, dtype=torch.float64),
        'e_fermi': torch.tensor(cpu_params.e_fermi, device=device, dtype=torch.float64),
        'w_func': torch.tensor(cpu_params.w_func, device=device, dtype=torch.float64),
        'A0': torch.tensor(cpu_params.A0, device=device, dtype=torch.float64),
        'w0': torch.tensor(cpu_params.w0, device=device, dtype=torch.float64),
        'pi': torch.tensor(np.pi, device=device, dtype=torch.float64)
    }

    # 이 dict를 사용하여 속성처럼 접근 가능한 객체로 만듭니다.
    class GPUStorage:
        def __init__(self, d):
            for k, v in d.items():
                setattr(self, k, v)

    return GPUStorage(params_dict)