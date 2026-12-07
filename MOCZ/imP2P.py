"""
not POSSIBLE: Maximum possible S = ( (K - 1)//2 - initialAsymmetry ) / factor
For msgBits=16 possible S = 2, while for msgBits = 31, possible S = 2, 4
NOTE: K = msgBits transmitted - log2(S); code should correct msgBits
mode = 0: SNR
     = 1: Eb/N0
"""
import numpy as np, os
from wirelessComm import (
    IMTemplate, SlowFadingChannel, PerformanceParameters, BCH
)
save_dir = 'results/simulation/IMMOCZ'
os.makedirs(save_dir, exist_ok=True)

m, t, Ns = 5, 2, 256
msgBits = 2**m-1
initialAsymmetry, factor, S = 3, 2, 4
K = int(msgBits - np.log2(S))
zeta, Rj, noIter = 1.15, 1.044, int(1e4)
EbN0_dB = np.arange(-5, 41, 3)
mode, chVar, Lh = 1, 0.86, [1, 4, 6]
FLAG = 'FS_CFO'
prepFlags = ['prep', 'noPrep']
schemes = ['IM-MOCZ', 'IM-MOCZ-BCH']
bch = BCH(m, t)
perParam = PerformanceParameters()
for prepFlag in prepFlags:
    pFlag = True if prepFlag == 'prep' else False
    system = IMTemplate(K, S, zeta, Rj, Ns, factor, initialAsymmetry, prepFlag=pFlag)
    for l in Lh:
        ENERGY = K + l
        for scheme in schemes:
            infoBits = K if scheme != 'IM-MOCZ-BCH' else K - m * t
            Rb_BW = (infoBits + system.addBitsLen) / ENERGY
            ber, per, papr, goodput, rotation = [], [], [], [], []
            for ebn0 in EbN0_dB:
                if mode == 0:
                    snr = ebn0
                else:
                    snr = ebn0 + 10 * np.log10(Rb_BW)
                ch = SlowFadingChannel(noise_var=10**(-snr/10), taps=l, chVar=chVar)
                if scheme == 'IM-MOCZ-BCH':
                    results = system.simulator(noIter, perParam, ch, ENERGY, FLAG, fec=bch)
                else:
                    results = system.simulator(noIter, perParam, ch, ENERGY, FLAG)
                ber.append(results['ber'])
                per.append(1 - results['pcr'])
                goodput.append(results['pcr'] * Rb_BW)
                papr.append(results['papr'])
                rotation.append(results['rotationEst'])
            np.savez_compressed(
                os.path.join(save_dir, f"{scheme}_L{l}_K{K}_{prepFlag}_{FLAG}.npz"),
                
                xlabelVal = EbN0_dB,
                xlabel = 'EbN0_dB' if mode == 1 else 'SNR_dB', 
                MODE = mode, 

                BER = ber,
                PER = per,
                PAPR = papr,
                GOODPUT = goodput,
                ROTATIONEST = rotation,

                # Simulation configuration
                K = K, # block-length, 
                msgBits= msgBits, S = S, 
                initialAsymmetry = initialAsymmetry, 
                Ns = Ns, factor = factor, 
                chVar = chVar, L = l,
                zetaJ = zeta, Rj = Rj,
                m = m, t = t,
                noIter = noIter,
                prep = prepFlag
            )
            print(f"K: {K}, prepFLAG: {prepFlag}, L: {l}, scheme: {scheme} Done")