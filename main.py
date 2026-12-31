from functools import partial
import librosa
import numpy as np
import scipy as sp
from scipy.fft import fft, ifft
import matplotlib.pyplot as plt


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


def h_morelet_scale_to_period(s, omg_0):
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


def cwt(y, omg, s, wavelet, normalization, wavelet_derivative, sst=False):
    J = len(s)
    N = len(y)

    Y = fft(y, norm='forward')
    W = np.zeros(shape=(J, N), dtype=np.complex128)

    if sst:
        W_dpsi = np.zeros(shape=(J, N), dtype=np.complex128)
        tau = np.zeros(shape=(J, N))
        W_xi = np.zeros(shape=(J, N), dtype=np.complex128)
        inst_frq = np.zeros(shape=(J, N))

    for j in range(J):
        psi = normalization(s[j]) * wavelet(omg, s[j])
        W[j, :] = ifft(Y*np.conj(psi), norm='forward')

        if sst:
            dpsi = wavelet_derivative(omg, s[j], psi=psi)
            W_dpsi[j, :] = ifft(Y*np.conj(dpsi), norm='forward')
            tau[j, :] = np.real(s[j]/1j * W_dpsi[j, :]/W[j, :])

            W_xi[j, :] = ifft(Y*np.conj(s[j]*omg*psi), norm='forward')
            inst_frq[j, :] = np.real(W_xi[j, :]/(s[j]*W[j, :]))

    if sst:
        return W, W_xi, inst_frq, W_dpsi, tau
    else:
        return W


def h_test_if(f0, chirp_rate, dt, wavelet, normalization, wavelet_derivative, scale_to_period):
    t = np.arange(start=0, stop=2, step=dt)
    y = np.cos(2*np.pi*(f0*t + 0.5*chirp_rate*t**2))

    N = len(y)
    omg = h_freq_grid(N, dt)
    s = h_scale_grid(2*dt*1.3, 0.125, dt, N)

    W, W_xi, inst_frq, _, _ = cwt(y, omg, s, wavelet, normalization, wavelet_derivative, sst=True)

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
        rtol=1e-1,
        atol=1e-4
    )


def h_test_gd(sgm, dt, wavelet, normalization, wavelet_derivative, scale_to_period):
    t = np.arange(start=0, stop=2, step=dt)
    y = sp.stats.norm.rvs(loc=0, scale=sgm, size=len(t))

    N = len(y)
    omg = h_freq_grid(N, dt)
    s = h_scale_grid(2*dt*1.3, 0.125, dt, N)

    W, _, _, _, tau = cwt(y, omg, s, wavelet, normalization, wavelet_derivative, sst=True)
    tau = tau + t

    W_ty = cwt(t*y, omg, s, wavelet, normalization, wavelet_derivative, sst=False)
    tau_test = np.real(W_ty/W)

    print(np.median((tau - tau_test).flatten()))
    print(np.median((np.abs(tau - tau_test)/tau).flatten()))

    fig, ax = plt.subplots(2, 1)
    ax[0].hist(tau.flatten(), bins=100)
    ax[1].hist(tau_test.flatten(), bins=100)

    fig, ax = plt.subplots(2, 1)
    ax[0].imshow(tau, origin='lower', aspect='auto', cmap='magma')
    ax[1].imshow(tau_test, origin='lower', aspect='auto', cmap='magma')

    dlt = 0.1
    absW = np.abs(W.flatten())
    fig, ax = plt.subplots()
    ax.scatter(tau.flatten()[absW > dlt], tau_test.flatten()[absW > dlt], s=2, alpha=0.2)
    ax.set_xlim(-30, 30)
    ax.set_ylim(-30, 30)


if __name__ == '__main__':
    """ Test group delay estimation """
    h_test_gd(2.142, 0.0001,
              partial(h_morlet_0, omg_0=8),
              partial(h_l2_normalization, dt=0.0001),
              partial(h_morlet_0_derivative, omg_0=8),
              partial(h_morelet_scale_to_period, omg_0=8))


    """ Test instantaneous frequency estimation """
    h_test_if(137, 229, 0.0001,
              partial(h_morlet_0, omg_0=8),
              partial(h_l2_normalization, dt=0.0001),
              partial(h_morlet_0_derivative, omg_0=8),
              partial(h_morelet_scale_to_period, omg_0=8))


    audiofile = 'audio.mp3'
    y, fs = librosa.load(audiofile, sr=None, mono=True, offset=0.0, duration=6.0)

    dt = 1/fs
    N = len(y)
    t = np.arange(N)*dt

    Y = fft(y, norm='forward')
    omg = h_freq_grid(N, dt)

    omg_0 = 8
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
    W_dpsi = np.zeros(shape=(J, N), dtype=np.complex128)
    tau = np.zeros(shape=(J, N))
    tau_test = np.zeros(shape=(J, N))
    tY = fft(t*y, norm='forward')
    for j in range(J):
        psi = (2*np.pi*s[j]/dt)**0.5 * h_morlet_0(omg, s[j], omg_0)
        dpsi = -s[j]*(s[j]*omg - omg_0)*psi
        W_omg[j, :] = ifft(Y*np.conj(s[j]*omg*psi), norm='forward')
        W_dpsi[j, :] = ifft(Y*np.conj(dpsi), norm='forward')

        tau[j, :] = t + np.real(s[j]/1j * W_dpsi[j, :]/W[j, :])
        tau_test[j, :] = np.real(ifft(tY*np.conj(psi), norm='forward')/W[j, :])

    # Display

    relerr = (np.abs(tau - tau_test)/tau).flatten()
    relerr = relerr[(relerr > np.percentile(relerr, 10)) & (relerr < np.percentile(relerr, 90))]
    fig4, ax4 = plt.subplots()
    ax4.hist(relerr, bins=100)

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

    lmd = (4*np.pi*s)/(omg_0 + np.sqrt(2 + omg_0**2))
    F = 1/lmd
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
