import numpy as np

def fourier(current, total_term, polarization):
    N = current.shape[0]
    T_tot = total_term[-1] - total_term[0]
    t_int = total_term[1] - total_term[0]
    omega = 2 * np.pi * np.arange(N) / T_tot

    integrand = np.dot(current, polarization)

    p_fft_current = np.zeros(N, dtype=np.complex128)

    for i, w in enumerate(omega):
        integral = 0.0 + 0.0j

        for j in range(N-1):
            integral += 0.5 * (integrand[j] * np.exp(1j * w * total_term[j]) + integrand[j + 1] * np.exp(1j * w * total_term[j + 1])) * t_int

        p_fft_current[i] = integral


    return omega, p_fft_current