# Equations

For bits \(b_k\in\{0,1\}\), BPSK uses
\[
s_k = 1 - 2b_k,
\]
with unit symbol energy. The hard decision is \(\hat b_k=1\) when the received
real component is negative, and 0 otherwise.

For QPSK bit pairs \((b_I,b_Q)\), the Gray-labeled constellation is
\[
s_k = \frac{(1-2b_I)+j(1-2b_Q)}{\sqrt{2}},
\]
also with unit symbol energy. Decisions use the signs of the in-phase and
quadrature components.

For coherent detection in complex AWGN, uncoded BPSK and Gray-coded QPSK have
the same bit error probability at equal \(E_b/N_0\):
\[
P_b = Q\left(\sqrt{2E_b/N_0}\right)
    = \frac{1}{2}\operatorname{erfc}\left(\sqrt{E_b/N_0}\right).
\]
At equal symbol energy and symbol rate, QPSK has twice the information rate
and 3.0103 dB less \(E_b/N_0\) than BPSK.

AWGN is parameterized by average sample/symbol SNR
\[
\mathrm{SNR}=\frac{E[|s|^2]}{E[|n|^2]}.
\]
At target SNR in dB, total noise power is \(P_n=P_s10^{-\mathrm{SNR}_{dB}/10}\).
For complex baseband noise, the I and Q component variances are each \(P_n/2\);
for real samples, the noise variance is \(P_n\).

Bit error rate is \(N_{\mathrm{bit,error}}/N_{\mathrm{bit}}\); symbol error
rate is the fraction of symbol groups containing at least one bit error;
packet error rate is the fraction of packets containing at least one bit
error. Delivered payload throughput is
\[
R_{\mathrm{payload}} =
\frac{N_{\mathrm{successful}}L_{\mathrm{payload}}}
{N_{\mathrm{total}}T_{\mathrm{packet}}}
\quad\text{bit/s}.
\]

## Deep-space link budget

For range \(R\), carrier wavelength \(\lambda=c/f_c\), and free-space
propagation:
\[
L_{\mathrm{FS}} = \left(\frac{4\pi R}{\lambda}\right)^2,\qquad
L_{\mathrm{FS,dB}} = 20\log_{10}\left(\frac{4\pi R f_c}{c}\right).
\]
Received power in dBW is
\[
P_{r,\mathrm{dBW}} = P_{t,\mathrm{dBW}} + G_t + G_r -
L_{\mathrm{FS,dB}} - L_{\mathrm{pointing}} - L_{\mathrm{other}},
\]
and \(P_r=10^{P_{r,\mathrm{dBW}}/10}\) W. Thermal noise is
\(P_n=k T_{\mathrm{sys}}B_n\) W. Therefore,
\[
\mathrm{SNR}=\frac{P_r}{kT_{\mathrm{sys}}B_n},\qquad
\frac{E_b}{N_0}=\frac{P_r}{kT_{\mathrm{sys}}R_b},\qquad
\left(\frac{E_b}{N_0}\right)_{\mathrm{dB}} =
\mathrm{SNR}_{\mathrm{dB}}+10\log_{10}\left(\frac{B_n}{R_b}\right).
\]

For positive receding radial velocity \(v_r\) and acceleration \(a_r\), the
first-order one-way Doppler convention used is
\[
f_D=-f_c\frac{v_r}{c},\qquad
\dot f_D=-f_c\frac{a_r}{c}.
\]

## Frequency and Kalman tracking

After removal of known pilot symbols, fit
\(\phi_n=\phi_0+2\pi f_D n/f_s+\epsilon_n\). The least-squares slope gives
\(\hat f_D=(f_s/2\pi)\hat{\mathrm{slope}}\); correction multiplies by
\(\exp(-j2\pi\hat f_D n/f_s)\).

The Kalman state and measurement are
\[
\mathbf{x}_k =
\begin{bmatrix} f_k\\\dot f_k\end{bmatrix},\quad
\mathbf{x}_{k+1} =
\begin{bmatrix}1&\Delta t\\0&1\end{bmatrix}\mathbf{x}_k+\mathbf{w}_k,\quad
z_k = \begin{bmatrix}1&0\end{bmatrix}\mathbf{x}_k+v_k.
\]
For continuous white acceleration spectral density \(q_a\)
\([\mathrm{Hz}^2/\mathrm{s}^3]\), the discrete process covariance is
\[
\mathbf{Q}_k=q_a
\begin{bmatrix}
\Delta t^3/3&\Delta t^2/2\\
\Delta t^2/2&\Delta t
\end{bmatrix}.
\]
