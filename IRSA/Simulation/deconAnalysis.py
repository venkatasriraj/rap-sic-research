"""
SIC-Deconvolution analysis with multitap channel for BMOCZ scheme
"""
import numpy as np
import os
from scipy.linalg import toeplitz
from wirelessComm import (
    BMOCZ, PerformanceParameters, SlowFadingChannel
)
chVar = 0.86
Q, noIter = 2, int(1e4)
SNR_dB = np.arange(-10, 30, 2)
perParam = PerformanceParameters()
save_dir = f'results/simulation/deconvolution'
os.makedirs(save_dir, exist_ok=True)
K = np.arange(16, 33, 4)
L = np.arange(2, 11)
for l in L:
    for k in K:
        energy = k + l
        system = BMOCZ(k, PZrad=0, Q=Q)
        PER1, BER1, residualErr, PER2, BER2  = [], [], [], [], []
        PER3, BER3, PER4, BER4 = [], [], [], []
        for snr in SNR_dB:
            ch = SlowFadingChannel(noise_var=10**(-snr/10), chVar=chVar, taps=l)
            pcr1, pcr2, ber1, ber2, err= 0, 0, 0, 0, 0
            pcr3, ber3, pcr4, ber4 = 0, 0, 0, 0
            for _ in range(noIter):
                msgU1 = np.random.randint(0, 2, k)
                msgU2 = np.random.randint(0, 2, k)

                sigU1 = system.transmitterRAP(msgU1, energy)
                sigU2 = system.transmitterRAP(msgU2, energy)

                coeff = ch.conMultitap(n=2)

                sigRxS1 = ch.sicTransmitMultitap([sigU1], [coeff[0]])
                sigRxS2 = ch.sicTransmitMultitap([sigU1, sigU2], coeff)

                msgS1, rotationHat, sigRx = system.receiverRAP(sigRxS1)
                sigRecon = system.transmitterRAP(msgS1, energy)

                pcr1 += perParam.pcr(msgS1, msgU1)
                ber1 += perParam.ber(msgS1, msgU1)

                row = np.zeros(l)
                row[0] = 1
                T = toeplitz(np.concatenate((sigRecon, np.zeros(l-1)), axis=None), row)
                # print(f'T shape: {T.shape}')
                # print(f'Len of sigRxS1: {len(sigRxS1)}')
                hEst = np.linalg.pinv( np.conjugate(T.T) @ T )  @ np.conjugate(T.T) @ sigRxS1                 
                err += np.sum(np.abs(coeff[0] - hEst))
# SIC if snr > 15dB
                sigRecovS2 = sigRxS2 - sigRxS1 if snr >= 15 else sigRxS2 - np.convolve(sigRecon, hEst)
                # sigRecovS2 = sigRxS2 - sigRxS1 
                msgS2, rotationHat, sigRx = system.receiverRAP(sigRecovS2)
                pcr2 += perParam.pcr(msgS2, msgU2)
                ber2 += perParam.ber(msgS2, msgU2)

                sigRecovS3 = sigRxS2 - np.convolve(sigRecon, hEst) 
                msgS3, rotationHat, sigRx = system.receiverRAP(sigRecovS3)
                pcr3 += perParam.pcr(msgS3, msgU2)
                ber3 += perParam.ber(msgS3, msgU2)

                sigRecovS4 = sigRxS2 - sigRxS1  
                msgS4, rotationHat, sigRx = system.receiverRAP(sigRecovS4)
                pcr4 += perParam.pcr(msgS4, msgU2)
                ber4 += perParam.ber(msgS4, msgU2)
                

            PER1.append(1 - pcr1/noIter)
            BER1.append(ber1/noIter)
            PER2.append(1 - pcr2/noIter)
            BER2.append(ber2/noIter)
            PER3.append(1 - pcr3/noIter)
            BER3.append(ber3/noIter)
            PER4.append(1 - pcr4/noIter)
            BER4.append(ber4/noIter)
            residualErr.append(err/noIter)
        print(f'K-{k}, L-{l} done')
        np.savez_compressed(

            os.path.join(save_dir, f'K{k}_L{l}.npz'),

            K=k, L=l, Q=Q, noIter=noIter, chVar=chVar,
            xLabelVal = SNR_dB,
            xLabel = 'SNR (dB)',

            PER1 = PER1,
            BER1 = BER1,
            PER2 = PER2,
            BER2 = BER2,
            PER3 = PER3,
            BER3 = BER3,
            PER4 = PER4,
            BER4 = BER4,
            residualErr = residualErr          
        )   

# check the code implementation once and store the data, plot it