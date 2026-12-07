"""
Here we will look at how the performance of the system is when we consider
a template which is normalised and another unnormalised template for
cross-correlation.

mode-0: SNR
mode-1: Eb/N0
"""
import numpy as np, os
from wirelessComm import (
    JUTTED, SlowFadingChannel, PerformanceParameters, JBMOCZ, BCH
)
save_dir = 'results/simulation/JBMOCZ/jutted'
os.makedirs(save_dir, exist_ok=True)

mArr = [5] # mArr = [4, 5, 6, 7]
t, Ns = 2, 256
EbN0_dB = np.arange(-5, 41, 3)
mode, chVar, Lh = 1, 0.86, [1, 4, 6]
zeta, Rj, noIter = 1.15, 1.044, int(1e4)
peaks = {1: [0], 2: [0, 3, 7], 3: [0, 5, 10, 15], 4: [0, 7, 17, 23], 5: [0, 7, 15, 21, 27]}
perParam = PerformanceParameters()
FLAG = 'FS_CFO'
prepFlags = ['noPrep'] # ['prep', 'noPrep']
schemes = ['J-BMOCZ', 'J-BMOCZ-BCH']
# ['MJ-BMOCZ-BCH', 'MJ-BMOCZ', 'J-BMOCZ', 'J-BMOCZ-BCH']
for m in mArr:
    K = 2**m - 1
    bch = BCH(m, t)
    for prepFlag in prepFlags:
        pFlag = True if prepFlag == 'prep' else False
        for l in Lh:
            ENERGY = K + l
            for scheme in schemes:
                infoBits = K - m * t if scheme == 'MJ-BMOCZ-BCH' or scheme == 'J-BMOCZ-BCH' else K
                Rb_BW = infoBits / ENERGY
                for PEAK in peaks.values():
                    if scheme == 'MJ-BMOCZ-BCH' or scheme == 'MJ-BMOCZ':
                        system = JUTTED(K, zeta=zeta, Ns=Ns, Rj=Rj, mPeak=PEAK, prepFlag=pFlag)
                    else:
                        system = JBMOCZ(K, zeta, Ns, Rj, PEAK)
                    ber, per, papr, goodput, rotation = [], [], [], [], []
                    for ebn0 in EbN0_dB:
                        if mode == 0:
                            snr = ebn0
                        else:
                            snr = ebn0 + 10 * np.log10(Rb_BW)
                        ch = SlowFadingChannel(noise_var=10**(-snr/10), taps=l, chVar=chVar)
                        if scheme == 'MJ-BMOCZ-BCH':
                            results = system.simulator(noIter, perParam, ch, ENERGY, FLAG, fec=bch)
                        elif scheme == 'MJ-BMOCZ':
                            results = system.simulator(noIter, perParam, ch, ENERGY, FLAG)
                        elif scheme == 'J-BMOCZ':
                            results = system.simulator(noIter, perParam, ch, ENERGY, FLAG)
                        elif scheme == 'J-BMOCZ-BCH':
                            results = system.simulatorBCH(noIter, perParam, ch, bch, ENERGY, FLAG)
                        ber.append(results['ber'])
                        per.append(1 - results['pcr'])
                        goodput.append(results['pcr'] * Rb_BW)
                        papr.append(results['papr'])
                        rotation.append(results['rotationEst'])
                    np.savez_compressed(
                        os.path.join(save_dir, f"{scheme}_{PEAK}_L{l}_K{K}_{prepFlag}_{FLAG}.npz"),
                        
                        xlabelVal = EbN0_dB,
                        xlabel = 'EbN0_dB' if mode == 1 else 'SNR_dB', 
                        MODE = mode, 

                        BER = ber,
                        PER = per,
                        PAPR = papr,
                        GOODPUT = goodput,
                        ROTATIONEST = rotation,

                        # Simulation configuration
                        K = K, # block-length
                        L = l, chVar = chVar,
                        Ns = Ns, noIter = noIter,
                        zetaJ = zeta, Rj = Rj,
                        m = m, t = t,
                        peak = PEAK, prep = prepFlag
                    )
                    print(f"K: {K}, prepFLAG: {prepFlag}, L: {l}, Peak: {PEAK}, scheme: {scheme} Done")