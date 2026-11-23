"""
Packet detection analysis include 
1 - timing offset estimation (LOS path)
tauS: AveTriED, MaxTriED for packet detection (it doesn't include nonsampling sapce)
tauHat: SPBS algorithm to identify the first path(or LOS path)
2 - Channel length estimation
Leff: CIRED
System setup include Ns = 4*Energy, L = K(max #taps)

"""
import numpy as np
from wirelessComm import (
    BMOCZ, PacketDetection, PerformanceParameters, SlowFadingChannel
)
K, Q = 16, 8
Lh, chVar = 10, 0.86
ENERGY = K + Lh
Nobs = 2 * ENERGY
P = 2
SNR_dB = 20
noiseVar = 10**(-SNR_dB/10)
system = BMOCZ(K, PZrad=0, Q=Q)
ch = SlowFadingChannel(noiseVar, chVar=chVar, taps=Lh)
perParam = PerformanceParameters()
pktDetect = PacketDetection(K, P, Nobs, Lh)

msgTx = np.random.randint(0, 2, K)
sigTx = system.transmitterRAP(msgTx, ENERGY=1)

sigRx, h = ch.frequencySelective(sigTx, noiseFlag=False)
print(f'channel: {h}, \nCh-tap energy: {np.abs(h)**2}')
var = np.random.randint(0, Nobs//3)
window = ch.awgn_noise(Nobs)
window[var: var+ENERGY] = sigRx

# strongest path based packet detection
tauS_hat = pktDetect.aveTriED(window, K, Nobs)
tauS_hatMax = pktDetect.maxTriED(window, K, Nobs)
# from the strongest path we need to identify the first-path of the packet
# noise power = noise variance = N0 = 10**(-SNR_dB/10)
tau_hat = pktDetect.spbs(window, noiseVar, tauS_hat, K, Lh)
# print(var, tauS_hat, tau_hat)
# Leff = pktDetect.cired(window, tau_hat, K, Lh, noiseVar)
# ---- Instead of tau_hat we will be sending var
Leff = pktDetect.cired(window, var, K, Lh, noiseVar)

# y_hat = window[tau_hat: tau_hat+Leff]
y_hat = window[var: var+Leff]
msgRx = system.fftDizet(y_hat, Q)

ber = perParam.ber(msgRx, msgTx)
print(f' var: {var}, TO (AveTriED): {tauS_hat}, TO (MaxTriED): {tauS_hatMax},'
      f'TO Est: {tau_hat}\n,L: {Lh}, Leff: {Leff}, ber: {ber}')