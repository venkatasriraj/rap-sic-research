"""
Sanity tests for different modulation schemes were done here
Under noise and block-fading channel
"""
import numpy as np
from wirelessComm import (
    JUTTEDfs, PerformanceParameters, SlowFadingChannel, BCH
)
m, t, Q, Ns = 5, 2, 32, 256
zeta, Rj, noIter = 1.15, 1.044, int(8e3)
K = 2**m-1
Lh, chVar = 1, 0.86
ENERGY, mode = K + Lh, 1
jSystem = JUTTEDfs(K, zeta, Rj=Rj, multiplePeak=False)
mjSystem = JUTTEDfs(K, zeta, Rj=Rj, multiplePeak=True)
bch = BCH(m, t)
perParam = PerformanceParameters()
ch = SlowFadingChannel(noise_var=40, taps=Lh, chVar=chVar)

results = jSystem.simulator(noIter, perParam, ch, ENERGY, Q, FLAG='CFO', noiseFlag=False)
print(f'BER for DiZeT-CFO: {results['ber']}')
# results = jSystem.simulatorBCH(noIter, perParam, ch, bch, ENERGY, Q, FLAG='CFO', noiseFlag=False)
# print(f'BER for DiZeT-CFO-BCH: {results['ber']}')
results = mjSystem.simulator(noIter, perParam, ch, ENERGY, Q, FLAG='CFO', noiseFlag=False)
print(f'BER for MJ-DiZeT-CFO: {results['ber']}')
# results = mjSystem.simulatorBCH(noIter, perParam, ch, bch, ENERGY, Q, FLAG='CFO', noiseFlag=False)
# print(f'BER for MJ-DiZeT-CFO-BCH: {results['ber']}')