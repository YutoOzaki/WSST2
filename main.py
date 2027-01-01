from functools import partial
import librosa
import numpy as np
import scipy as sp
from scipy.fft import fft, ifft
import matplotlib.pyplot as plt
from datetime import datetime


def h_morlet_0(omg, s, omg_0):
    H = omg > 0
    return np.pi**(-0.25) * H * np.exp(-0.5*(s*omg - omg_0)**2)


def h_morlet_0_derivative(omg, s, omg_0, **kwargs):
    if "psi" in kwargs:
        return -s*(s*omg - omg_0) * kwargs.get("psi")
    else:
        return -s*(s*omg - omg_0) * h_morlet_0(omg, s, omg_0)


def h_l2_normalization(s, dt):
    return (2*np.pi*s/dt)**0.5


def h_morlet_period_to_scale(lmd, omg_0):
    return lmd/(4*np.pi) * (omg_0 + np.sqrt(2 + omg_0**2))


def h_morlet_scale_to_period(s, omg_0):
    return 4*(np.pi*s) / (omg_0 + np.sqrt(2 + omg_0**2))


def h_freq_grid(N, dt):
    k = np.arange(N)
    omg = (2*np.pi*k) / (N*dt)
    idx_neg = k > (N/2)
    omg[idx_neg] = -omg[idx_neg]
    return omg


def h_scale_grid(s_0, dj, dt, N):
    J = np.floor(dj**(-1) * np.log2(N*dt/s_0)).astype(int)
    s = s_0*2**(np.arange(J)*dj)
    return s


def cwt(y, omg, s, wavelet, normalization, t, wavelet_derivative, sst=False):
    J = len(s)
    N = len(y)

    Y = fft(y, norm='forward')
    W = np.zeros(shape=(J, N), dtype=np.complex128)

    if sst:
        tY = fft(t*y, norm='forward')
        W_tY = np.zeros(shape=(J, N), dtype=np.complex128)
        W_dpsi = np.zeros(shape=(J, N), dtype=np.complex128)
        W_xi = np.zeros(shape=(J, N), dtype=np.complex128)
        W_xisq = np.zeros(shape=(J, N), dtype=np.complex128)
        W_dpsixi = np.zeros(shape=(J, N), dtype=np.complex128)
        inst_frq = np.zeros(shape=(J, N), dtype=np.complex128)
        q = np.zeros(shape=(J, N), dtype=np.complex128)
        dtau = np.zeros(shape=(J, N), dtype=np.complex128)

    for j in range(J):
        psi = normalization(s[j]) * wavelet(omg, s[j])
        W[j, :] = ifft(Y*np.conj(psi), norm='forward')

        if sst:
            W_tY[j, :] = ifft(tY*np.conj(psi), norm='forward')

            W_xi[j, :] = ifft(Y*np.conj(s[j]*omg*psi), norm='forward')
            inst_frq[j, :] = W_xi[j, :]/(s[j]*W[j, :])

            dpsi = wavelet_derivative(omg, s[j], psi=psi)
            W_dpsi[j, :] = ifft(Y*np.conj(dpsi), norm='forward')

            W_xisq[j, :] = ifft(Y*np.conj((s[j]*omg)**2 * psi), norm='forward')
            W_dpsixi[j, :] = ifft(Y*np.conj(s[j]*omg*dpsi), norm='forward')

            q[j, :] = ((1j/s[j]) *
                       (W_xisq[j, :]*W[j, :] - W_xi[j, :]**2) /
                       (s[j]*W[j, :]**2 + W_dpsixi[j, :]*W[j, :] - W_dpsi[j, :]*W_xi[j, :]))
            dtau[j, :] = 1 + (W_dpsixi[j, :]*W[j, :] - W_dpsi[j, :]*W_xi[j, :]) / (s[j]*W[j, :]**2)

    if sst:
        tau = W_tY/W
        inst_frq2 = inst_frq + q*(t - tau)
        eps = np.percentile(np.abs(dtau).flatten(), 1)
        inst_frq2[np.abs(dtau) <= eps] = inst_frq[np.abs(dtau) <= eps]

        return (W, W_xi, inst_frq, W_tY, tau,
                W_dpsi, W_xisq, W_dpsixi, q, inst_frq2, dtau)
    else:
        return W


def h_test_if(f0, chirp_rate, dt, wavelet, normalization, wavelet_derivative, scale_to_period):
    t = np.arange(start=0, stop=2, step=dt)
    y = np.cos(2*np.pi*(f0*t + 0.5*chirp_rate*t**2))

    N = len(y)
    omg = h_freq_grid(N, dt)
    s = h_scale_grid(2*dt*1.3, 0.125, dt, N)

    W, _, inst_frq, _, _, _, _, _, _, _, _ = cwt(y, omg, s, wavelet, normalization, t, wavelet_derivative, sst=True)
    inst_frq = np.real(inst_frq)

    # Visual inspection
    dlt = 0.1
    absW = np.abs(W)
    inst_frq_plot = []
    t_plot = []
    inst_frq_ref = []
    inst_frq_analytical = f0 + chirp_rate * t

    for n in range(N):
        idx_dlt = np.where(absW[:, n] > dlt)[0]
        inst_frq_plot.extend(inst_frq[idx_dlt, n])
        t_plot.extend(np.repeat(t[n], len(idx_dlt)))
        inst_frq_ref.extend(np.repeat(2*np.pi*inst_frq_analytical[n], len(idx_dlt)))

    t_plot = np.array(t_plot)
    inst_frq_plot = np.array(inst_frq_plot)
    inst_frq_ref = np.array(inst_frq_ref)

    F = 1/scale_to_period(s)

    fig, ax = plt.subplots(3, 1)
    ax[0].plot(t, y)
    ax[0].set_xlim(0.5, 0.75)
    ax[1].pcolormesh(t, F, np.abs(W) ** 2, cmap='magma')
    ax[1].set_ylim(0, 1000)
    ax[1].plot(t, inst_frq_analytical, c="red", lw=1)
    ax[2].scatter(t_plot, inst_frq_plot, s=2, alpha=0.1)
    ax[2].plot(t, (2*np.pi)*inst_frq_analytical, c="red", lw=1)
    ax[2].set_ylim(0, (2*np.pi)*1000)

    # Numerical test
    np.testing.assert_allclose(
        inst_frq_plot[(t_plot > 0.1) & (t_plot < (t[-1] - 0.1))],
        inst_frq_ref[(t_plot > 0.1) & (t_plot < (t[-1] - 0.1))],
        rtol=1e-2,
        atol=1e-2
    )


def h_test_gd(dt, wavelet, normalization, wavelet_derivative, scale_to_period):
    t = np.arange(start=0, stop=2, step=dt)
    y = np.zeros(len(t))
    y += sp.stats.norm.pdf(t, loc=0.7, scale=0.01)

    N = len(y)
    omg = h_freq_grid(N, dt)
    s = h_scale_grid(2*dt*1.3, 0.125, dt, N)

    W, _, _, _, tau, W_dpsi, _, _, _, _, _ = cwt(y, omg, s, wavelet, normalization, t, wavelet_derivative, sst=True)
    tau = np.real(tau)

    tau_test = t + np.real(W_dpsi/(1j*W))

    # Visual inspection
    fig, ax = plt.subplots(4, 1)
    for j in range(4):
        ax[j].plot(t, tau[20*(j+1), :])
        ax[j].plot(t, tau_test[20*(j+1), :], color="red")
        ax[j].set_title("F = {}".format(1/scale_to_period(s[20*(j+1)])))


def h_test_dtau(dt, wavelet, normalization, wavelet_derivative, scale_to_period):
    t = np.arange(start=0, stop=2, step=dt)
    y = sp.stats.norm.rvs(loc=0, scale=3.121, size=len(t))

    N = len(y)
    omg = h_freq_grid(N, dt)
    s = h_scale_grid(2 * dt * 1.3, 0.125, dt, N)

    W, _, _, _, tau, W_dpsi, _, _, _, _, dtau = cwt(y, omg, s, wavelet, normalization, t, wavelet_derivative, sst=True)

    dtau_test = (tau[:, 2:-1] - tau[:, 0:-3])/(2*dt)

    # Visual inspection
    fig, ax = plt.subplots(2, 1)
    ax[0].plot(np.real(dtau[55, 2001:18001] - dtau_test[55, 2000:18000]))
    ax[1].plot(np.real(dtau[55, 2001:2100]))
    ax[1].plot(np.real(dtau_test[55, 2000:2099]), c="red", linestyle=":")


def h_test_q(f0, chirp_rate, dt, wavelet, normalization, wavelet_derivative, scale_to_period):
    t = np.arange(start=0, stop=2, step=dt)
    y = np.cos(2*np.pi*(f0*t + 0.5*chirp_rate*t**2))

    N = len(y)
    omg = h_freq_grid(N, dt)
    s = h_scale_grid(2*dt*1.3, 0.125, dt, N)

    W, _, _, _, _, _, _, _, q, _, _ = cwt(y, omg, s, wavelet, normalization, t, wavelet_derivative, sst=True)
    q = np.real(q)

    # Visual inspection
    dlt = 0.1
    absW = np.abs(W)
    q_plot = []
    t_plot = []
    q_ref = []
    q_analytical = chirp_rate

    for n in range(N):
        idx_dlt = np.where(absW[:, n] > dlt)[0]
        q_plot.extend(q[idx_dlt, n])
        t_plot.extend(np.repeat(t[n], len(idx_dlt)))
        q_ref.extend(np.repeat(2*np.pi*q_analytical, len(idx_dlt)))

    t_plot = np.array(t_plot)
    q_plot = np.array(q_plot)
    q_ref = np.array(q_ref)

    F = 1/scale_to_period(s)

    fig, ax = plt.subplots(3, 1)
    ax[0].plot(t, y)
    ax[0].set_xlim(0.5, 0.75)
    ax[1].pcolormesh(t, F, np.abs(W) ** 2, cmap='magma')
    ax[1].set_ylim(0, 1000)
    ax[1].plot(t, f0+chirp_rate*t, c="red", lw=1)
    ax[2].scatter(t_plot, q_plot, s=2, alpha=0.1)
    ax[2].plot([t[0], t[-1]], [(2*np.pi)*q_analytical, (2*np.pi)*q_analytical], c="red", lw=1)

    # Numerical test
    np.testing.assert_allclose(
        q_plot[(t_plot > 0.1) & (t_plot < (t[-1] - 0.1))],
        q_ref[(t_plot > 0.1) & (t_plot < (t[-1] - 0.1))],
        rtol=1e-4,
        atol=1e-4
    )


if __name__ == '__main__':
    """ Test the derivative of group delay """
    h_test_dtau(0.0001,
                partial(h_morlet_0, omg_0=8),
                partial(h_l2_normalization, dt=0.0001),
                partial(h_morlet_0_derivative, omg_0=8),
                partial(h_morlet_scale_to_period, omg_0=8))


    """ Test group delay estimation """
    h_test_gd(0.0001,
              partial(h_morlet_0, omg_0=8),
              partial(h_l2_normalization, dt=0.0001),
              partial(h_morlet_0_derivative, omg_0=8),
              partial(h_morlet_scale_to_period, omg_0=8))


    """ Test instantaneous frequency estimation """
    h_test_if(137, 229, 0.0001,
              partial(h_morlet_0, omg_0=8),
              partial(h_l2_normalization, dt=0.0001),
              partial(h_morlet_0_derivative, omg_0=8),
              partial(h_morlet_scale_to_period, omg_0=8))


    """ Test chirp rate estimation """
    h_test_q(201, 302, 0.0001,
              partial(h_morlet_0, omg_0=8),
              partial(h_l2_normalization, dt=0.0001),
              partial(h_morlet_0_derivative, omg_0=8),
              partial(h_morlet_scale_to_period, omg_0=8))


    """ Analysis """
    audiofile = 'audio.mp3'
    y, fs = librosa.load(audiofile, sr=22050, mono=True, offset=0.0, duration=6.0)
    omg_0 = 8

    dt = 1/fs
    N = len(y)
    t = np.arange(N)*dt

    omg = h_freq_grid(N, dt)
    s = h_scale_grid(2*dt*1.5, 0.125, dt, N)

    wavelet = partial(h_morlet_0, omg_0=omg_0)
    normalization = partial(h_l2_normalization, dt=0.0001)
    wavelet_derivative = partial(h_morlet_0_derivative, omg_0=omg_0)

    W, _, _, _, tau, _, _, _, _, inst_frq2, _ = (
        cwt(y, omg, s, wavelet, normalization, t, wavelet_derivative, sst=True))

    # Reallocation
    idx_H = np.arange(start=0, stop=N, step=int(0.005 * fs))

    inst_frq2_re = np.real(inst_frq2[:, idx_H])/(2*np.pi)
    dlt = np.percentile(np.abs(W).flatten(), 5)
    absW = np.abs(W[:, idx_H])

    F = 1/h_morlet_scale_to_period(s, omg_0)
    omg_target = 440*2**(np.arange(start=-5360, stop=5400, step=10)/1200)
    #omg_target = F

    T = np.zeros(shape=(len(omg_target), absW.shape[1]), dtype=np.complex128)

    for j in range(absW.shape[0]):
        if j % 10 == 0:
            print("{}: j = {}".format(datetime.now(), j))

        for n in range(T.shape[1]):
            freq = inst_frq2_re[j, n]

            if absW[j, n] > dlt and np.isfinite(freq) and freq > 0:
                freq_alloc = freq
            else:
                freq_alloc = F[j]

            idx = np.argmin(np.abs(freq_alloc - omg_target))
            idx = np.min(np.max([idx, 1]))

            dltomg = omg_target[idx] - omg_target[idx - 1]

            if j == 0: # Approximation
                dlts = s[1] - s[0]
            else:
                dlts = s[j] - s[j - 1]

            T[idx, n] += W[j, idx_H[n]]*dlts/(s[j]**1.5 * dltomg)

    fig, ax = plt.subplots(2, 1)
    ax[0].pcolormesh(t[idx_H], F, np.log(absW**2), cmap='magma')
    ax[1].pcolormesh(t[idx_H], omg_target, np.log(np.abs(T)**2), cmap='magma')







    Y = fft(y, norm='forward')
    omg = h_freq_grid(N, dt)

    s_0 = h_morlet_period_to_scale(2 * dt, omg_0)
    dj = 0.125
    s = h_scale_grid(s_0, dj, dt, N)

    J = len(s)
    sgm_wn = 2.33424
    wn = sp.stats.norm.rvs(loc=0, scale=sgm_wn, size=N)
    Y_wn = fft(wn, norm='forward')
    E = np.zeros(J)
    W = np.zeros(shape=(J, N), dtype=np.complex128)
    W_wn = np.zeros(shape=(J, N), dtype=np.complex128)
    W_dlt = np.zeros(J)
    for j in range(J):
        psi = (2*np.pi*s[j]/dt)**0.5 * h_morlet_0(omg, s[j], omg_0)
        E[j] = np.sum(np.abs(psi)**2)
        W[j, :] = ifft(Y*np.conj(psi), norm='forward')
        W_wn[j, :] = ifft(Y_wn*np.conj(psi), norm='forward')
        W_dlt[j] = np.sum(np.conj(psi))/N

    # reconstruction
    x = np.zeros(N)
    C_dlt = 0
    for j in range(J):
        x = x + np.real(W[j, :])/np.sqrt(s[j])
        C_dlt += np.real(W_dlt[j])/np.sqrt(s[j])
    x = x/C_dlt

    # SST terms
    W_omg = np.zeros(shape=(J, N), dtype=np.complex128)
    for j in range(J):
        psi = (2*np.pi*s[j]/dt)**0.5 * h_morlet_0(omg, s[j], omg_0)
        W_omg[j, :] = ifft(Y*np.conj(s[j]*omg*psi), norm='forward')

    # Display
    j = 52
    n = 62001
    print('dW_t = {} (ref: {})'.format(1j/s[j]*W_omg[j, n], (W[j, n+1] - W[j, n-1])/(2*dt)))

    fig1, ax1 = plt.subplots()
    ax1.plot(E/N)

    fig3, ax3 = plt.subplots(4, 1)
    ax3[0].plot(t, y)
    ax3[1].plot(t, x)
    ax3[2].plot(t, x - y)
    ax3[3].plot(t, x)
    ax3[3].plot(t, y, linestyle=":")
    ax3[3].set_xlim(2, 2.1)

    print("Fourier power of white noise: {} (ref: {}))".format(
        np.mean(np.abs(Y_wn.flatten())**2), sgm_wn**2/N
    ))

    print("Wavelet power of white noise: {} (ref: {}))".format(
        np.mean(np.abs(W_wn.flatten()) ** 2), sgm_wn**2
    ))

    fig2, ax2 = plt.subplots()
    im = ax2.imshow(np.log(np.abs(W)**2),
                    extent=[t[0], t[-1], F[0], F[-1]],
                    origin='lower', aspect='auto', cmap='magma')
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Frequency [Hz]")
    ax2.set_title("Log wavelet power spectrum")
    fig2.colorbar(im, ax=ax2, label="PSD [dB]")
    plt.tight_layout()
    plt.show()
