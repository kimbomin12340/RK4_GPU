import numpy as np
from typing import NamedTuple


# 1. 냉장고 설계도 (구조체 정의)
class PhysicsParams(NamedTuple):
    # 단위 및 상수
    astr: float;
    eV: float;
    pi: float;
    fs: float;
    sol: float
    kB_au: float
    w0: float

    kb: float;
    delta: float
    ci: complex;
    hber: float


    # 격자 및 구조 정보
    a_1: np.ndarray
    a_2: np.ndarray
    b_1: np.ndarray
    b_2: np.ndarray
    atom_pos: np.ndarray
    U: np.ndarray  # nrmax를 반영한 격자 벡터 묶음
    norb: int
    cutoff: float
    uc_area: float

    # 에너지 파라미터
    e_fermi: float
    w_func: float
    v_pppi_0: float
    v_ppsgm_0: float
    dlt_0: float
    a_0: float
    d_0: float
    Temper: float
    A0: float


# 2. 냉장고를 채우는 함수 (초기화)
def initialize_params():
    # --- 기존 변수 설정 ---
    astr = 1.8897259886
    eV = 0.036749323858378
    pi = np.pi
    fs = 41.341374575751
    sol = 137.0
    kB_au = 3.1668114e-6

    kb = 8.6173e-5 * eV
    delta = 1e-6
    ci = 1j
    hber = 1
    e_fermi = 0.0 * eV
    w_func = 0.0 * eV
    c = 137
    w0 = 0.26 * eV

    A0 = 0.000126 / w0
    Temper = 300.0

    nrmax = 3

    a = 2.46 * astr

    a_1 = a * np.array([1.0, 0.0, 0.0])
    a_2 = a * np.array([0.5, np.sqrt(3.0) / 2.0, 0.0])

    b_1 = (2 * pi / a) * np.array([1.0, -1.0 / np.sqrt(3.0), 0.0])
    b_2 = (2 * pi / a) * np.array([0.0, 2.0 / np.sqrt(3.0), 0.0])

    tau_1_vec = (2.0 * a_2 - a_1) / 3.0

    atom_pos = np.array([tau_1_vec, np.zeros(3)])
    norb = atom_pos.shape[0]
    cutoff = 1.1 * np.sqrt(np.sum(tau_1_vec ** 2))

    uc_area = np.linalg.norm(np.cross(a_1, a_2))

    # Hopping 파라미터
    v_pppi_0 = -2.7 * eV
    v_ppsgm_0 = 0.48 * eV
    dlt_0 = 0.184 * a
    a_0 = a / np.sqrt(3.0)
    d_0 = 3.35 * astr

    # --- U 벡터 (격자 합) 미리 계산 ---
    ir = np.arange(-nrmax, nrmax + 1)
    ir1, ir2 = np.meshgrid(ir, ir, indexing='ij')
    ir1 = ir1.flatten()
    ir2 = ir2.flatten()
    U = ir1[:, None] * a_1 + ir2[:, None] * a_2

    # --- 냉장고 포장 ---
    return PhysicsParams(
        astr=astr, eV=eV, fs=fs, sol=sol, kb=kb, ci=ci, hber=hber,
        a_1=a_1, a_2=a_2, b_1=b_1, b_2=b_2, A0=A0, Temper=Temper, kB_au=kB_au, atom_pos=atom_pos, U=U, norb=norb,delta=delta,
        cutoff=cutoff, uc_area=uc_area, e_fermi=e_fermi, w_func=w_func, pi=pi, w0=w0,
        v_pppi_0=v_pppi_0, v_ppsgm_0=v_ppsgm_0, dlt_0=dlt_0, a_0=a_0, d_0=d_0
    )