"""
Higher-order point-to-point communication link
"""
import numpy as np, os
from wirelessComm import (
    SlowFadingChannel, PerformanceParameters, HighOrder, BCH
)
save_dir = 'results/simulation/PMOCZ/anchor'
os.makedirs(save_dir, exist_ok=True)

m, t, noIter = 5, 2, int(1e4)
EbN0_dB = np.arange(-5, 41, 3)
mode, chVar, Lh = 1, 0.86, [1, 4, 6]
FLAG = 'FS_CFO'
schemes = ['HO-MOCZ', 'HO-MOCZ-BCH']
msgBits, M = 2**m-1, 4
K = int(np.ceil(msgBits/(1 + np.log2(M))) + 1) # 1 additional sector for anchor/pilot
bch = BCH(m, t)
perParam = PerformanceParameters()
system = HighOrder(K, msgBits, M)
for l in Lh:
    ENERGY = K + l
    for scheme in schemes:
        infoBits = msgBits - m * t if scheme == 'HO-MOCZ-BCH' else msgBits
        Rb_BW = infoBits / ENERGY
        ber, per, papr, goodput, rotation = [], [], [], [], []
        for ebn0 in EbN0_dB:
            if mode == 0:
                snr = ebn0
            else:
                snr = ebn0 + 10 * np.log10(Rb_BW)
            ch = SlowFadingChannel(noise_var=10**(-snr/10), taps=l, chVar=chVar)
            if scheme == 'HO-MOCZ':
                results = system.simulator(noIter, perParam, ch, ENERGY, FLAG)
            elif scheme == 'HO-MOCZ-BCH':
                results = system.simulator(noIter, perParam, ch, ENERGY, FLAG, fec=bch)
            ber.append(results['ber'])
            per.append(1 - results['pcr'])
            goodput.append(results['pcr'] * Rb_BW)
            papr.append(results['papr'])
            rotation.append(results['rotationEst'])
        np.savez_compressed(
            os.path.join(save_dir, f'{scheme}_L{l}_{msgBits}_M{M}_{FLAG}.npz'),

            xlabelVal = EbN0_dB,
            xlabel = 'EbN0_dB' if mode == 1 else 'SNR_dB', 
            MODE = mode, 

            BER = ber,
            PER = per,
            PAPR = papr,
            GOODPUT = goodput,
            ROTATIONEST = rotation,

            # Simulation configuration
            K = K, # number of sectors
            M = M, msgBits = msgBits,
            L = l, chVar = chVar,
            m = m, t = t,
            noIter = noIter,
            FLAG = FLAG
        )
        print(f'Scheme: {scheme}, L-{l} Done')