"""
study of timing offset (packet detection) for MOCZ
ENERGY at x0 and xK will be same when msgTx have equal number of ones and zeros
coefficient x0 is positive while xK is negative

We consider an observation window of length Nobs = 2 * N = 2 * (K+L), when 
convolved with huffman bracket(filter), the filter output is of length = Nobs + K
As the ACF of huffman polynomial is of trident structure, we identify the samples
which has maximum combined energy of three peaks.
For K >= 2, 0.25 < ita <= 0.5
Nobs: observation window 
obsLen: to identify the peak after convolution

In maxTriED, we identify the phase 'psi' which has the maximum center energy

L: Maximum number of channel taps
"""
import numpy as np

class PacketDetection:

    def __init__(self, K, P, Nobs, L, chVar=0.86):
        self.K = K
        self.P = P
        self.Nobs = Nobs
        self.L = L
        self.chVar = chVar

    def sidePeakED(self, sigRx, K, Nobs):
        sigRx = np.abs(sigRx)**2
        obsLen = Nobs - K
        array = np.zeros(obsLen)
        for i in range(obsLen):
            array[i] = sigRx[i] + sigRx[i+K]
        return np.argmax(array)

    def filterPsi(self, sigRx, K, psi=np.pi):
        hb_psi = np.concatenate(([np.exp(-1j*psi)], [0]*(K-1), [1]), axis=None)
        return np.abs(np.convolve(sigRx, hb_psi))**2

    def filterPsiP(self, sigRx, K, P=2):
        psiP = 2 * np.pi * np.arange(P) / P
        bracketFilterOutput = np.zeros(len(sigRx)+K)
        for psi in psiP:
            hb_psi = np.concatenate(([np.exp(-1j*psi)], [0]*(K-1), [1]), axis=None)
            bracketFilterOutput += np.abs(np.convolve(sigRx, hb_psi))**2
        bracketFilterOutput /= P
        return bracketFilterOutput

    def peakDetector(self, array):
#Non-maximum suppression(NMS)
        argMax = np.argsort(array)[::-1]
        peaks = []
        for i in argMax:
            lower = max(i - self.K - self.L + 1, 0)
            upper = min(i + self.K + self.L -1, len(array))
            if not any(lower <= p < upper for p in peaks):
                peaks.append(i)
        return np.sort(peaks)

    def aveTriED(self, sigRx, K, Nobs, P=2):
        filterOutput = self.filterPsiP(sigRx, K, P)
# Nobs = len(sigRx)
        obsLen = Nobs - 1 * K
        array = np.zeros(obsLen)
        for i in range(obsLen):
    # combined energy of three peaks; center peak has more weight
            array[i] = filterOutput[i] + 2 * filterOutput[i+K] + filterOutput[i+2*K]
    # delay_hat = argmax(array)
        return np.argmax(array)

    def maxTriED(self, sigRx, K, Nobs, P=6):
        psiP = 2 * np.pi * np.arange(P) / P
        filterOutputPsi = np.zeros(len(psiP), dtype=list)
        for i, psi in enumerate(psiP):
            filterOutputPsi[i] = self.filterPsi(sigRx, K, psi)
        obsLen = Nobs - 1 * K
        array = np.zeros(obsLen)
        for i in range(obsLen):
            temp, p = 0, 0
            for j in range(filterOutputPsi.shape[0]):
                if filterOutputPsi[j][i+K] > temp:
                    temp = filterOutputPsi[j][i+K]
                    p = j
            array[i] = filterOutputPsi[p][i] + 2 * filterOutputPsi[p][i+K] + filterOutputPsi[p][i+2*K]
        return np.argmax(array)

# SPBS: Strongest-Path-Back-Step
    def spbs(self, sigRx, noisePower, tauS_hat, K, L):
        r0 = np.abs(sigRx)**2 / noisePower
        zeta0 = np.sum(r0[tauS_hat: tauS_hat+K+1]) * (K+1)**-1
        zeta = 2 + 18 * np.log10(zeta0) 
        tau_hat = tauS_hat
        cumulativeSum = np.cumsum(r0[:tauS_hat][::-1])
        for b in range(1, min(tauS_hat, L-1)+1):
            # print(r0[tauS_hat-b], zeta, zeta0, cumulativeSum[b-1], b*zeta*(1+np.log10(b))**-1)
            # if r0[tauS_hat-b] > zeta and cumulativeSum[b-1] > b*zeta* (1+np.log10(b))**-1:
            #     tau_hat = tauS_hat - b
            if r0[tauS_hat-b] > zeta0 and cumulativeSum[b-1] > b*zeta0* (1+np.log2(b))**-1:
                tau_hat = tauS_hat - b
        return tau_hat

#CIR Energy Detector (CIRED)
    def cired(self, sigRx, tau_hat, K, L, noisePower):
# Er: total energy of the received signal of length K+L from index tau_hat
        r0 = np.abs(sigRx)**2 / noisePower
# is the definition of Er correct?
        # Er = np.sum(r0[tau_hat: tau_hat+K+L])
        Er = np.sum(r0[tau_hat+K+1: tau_hat+K+L])
# r0[tau_hat+K] is the xK coefficient of the transmitted signal
        Eh = np.sum(r0[tau_hat+K+1: tau_hat+K+L]) - L
        Eeff = r0[tau_hat+K+1]
        Leff = 1
        # mu = 1 - L * (Eh * (1 + np.log10(np.log10(Eh)) ) )**-1
        mu = 1 - L * (Eh + np.log10(np.log10(Eh)) )**-1
        print(f'Instantaneous Ch Energy: {r0[tau_hat+K+1: tau_hat+K+L]},' 
              f'\nAssumed Ch Energy: {Eh}')
        print(f'mu: {mu}, Er: {Er}, mu*Er: {mu*Er}, Eeff: {Eeff}')
        print(f'Eh: {Eh}, mu*Eh: {mu*Eh}')
        print(f'mu(Eh*): {1 - L * (Eh * (1 + np.log10(np.log10(Eh)) ) )**-1}'
              f'\nmu(Eh+): {mu}')
        while Eeff < mu * Eh:
            Leff += 1
            Eeff += r0[tau_hat+K+Leff]
            print(tau_hat, tau_hat+K+Leff, Eeff)
        return Leff