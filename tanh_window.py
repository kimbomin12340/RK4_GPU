import numpy as np

def tanh_window(t, T_tot, smoothness):
    t_rel = t - T_tot / 2
    T_active = T_tot * 0.9  # 90% 영역까지는 1에 가깝게 유지
    return 0.5 * (np.tanh((t_rel + T_active/2) / smoothness) -
                  np.tanh((t_rel - T_active/2) / smoothness))