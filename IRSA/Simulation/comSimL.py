"""
Combined plots for BMOCZ and DBPSK with and without pilot
with baseline for system performance without SIC over varied Load
n: number of users
m: number of slots

SIMULATOR arguments:
( system, ch, chEst, slots=20, users=20, degree=2, pktSize=31, Q=32, 
maxIter='None', energy='None', scheme='DPSK', chMode='BF', cfo=False)

uID = [0, n-1]

We considered 2 CFO modes for simulation.
    CFOmode - 0: All users have same CFO for a frame
    CFOmode - 1: Each user may have distinct CFO for a frame;
                - It is reflected in frame build method.
"""
import numpy as np
import os
from wirelessComm import (
    BMOCZ, DPSK, SlowFadingChannel, ChannelEstimation, SIMULATORDPSK, 
    SIMULATORMOCZ, JBMOCZ, JUTTEDfs, SBMOCZ  
)
m, n = 20, 20
save_dir = f'results/simulation/U{m}_S{n}'
os.makedirs(save_dir, exist_ok=True)
degree = 2 # SLOT-DISTRIBUTION
peakLoad = n/m
LOAD = np.arange(0.1, peakLoad+0.1, 0.1)
SNR_dB, noIter = 15, int(1e4)
zetaJ, Rj, Ns = 1.15, 1.044, 256
zetsS, Rs = 0.0545, 1.0475
mPeak = [0, 7, 17, 23]
packetSize, uId = 31, 1  # K = packetSize

fecM, fecT = 5, 2
# BMOCZ Parameters
Q = 32
# DBPSK Parameters - We are noy using this 
accessCode = [1, 0] * 4
lenAC = 8
chEst = ChannelEstimation()
L, chVar = [1, 4, 6], 0.86 # [1, 4, 6]
modes = ['SIC', 'noSIC', 'CSI'] # ['SIC', 'noSIC', 'CSI']
# modes = ['CSI']
cfoModes = ['CFO', 'noCFO']
CFOmode = 1
# cfo = 'noCFO'

for l in L:
    ch = SlowFadingChannel(noise_var=10**(-SNR_dB/10), taps=l, chVar=chVar)
    if l == 1:
        schemes = ['SBMOCZ']
        # schemes = ['BMOCZ', 'DPSK', 'JBMOCZ', 'SBMOCZ', 'DiZeT-CFO', 'MJBMOCZ', 'MJ-DiZeT-CFO', 'DiZeT-CFO-BCH', 'MJ-DiZeT-CFO-BCH']
    else:
        schemes = ['SBMOCZ']
        # schemes = ['BMOCZ', 'JBMOCZ', 'SBMOCZ', 'DiZeT-CFO', 'MJBMOCZ', 'MJ-DiZeT-CFO', 'DiZeT-CFO-BCH', 'MJ-DiZeT-CFO-BCH']

    for cfo in cfoModes:
        cfoMode = True if cfo == 'CFO' else False 
        infoBits = packetSize

        for scheme in schemes:
            if scheme == 'BMOCZ':
                if cfoMode:
                    infoBits = packetSize - fecM * (fecT + 1)
                system = BMOCZ(packetSize, PZrad=0, Q=2)
                sim = SIMULATORMOCZ(system, ch, chEst, m, n, degree, packetSize, Q, scheme=scheme, FEC='ACPC' if cfoMode else 'None', infoBits=infoBits, cfo=cfoMode, CFOmode=CFOmode)
            elif scheme == 'DPSK':
                system = DPSK()
                sim = SIMULATORDPSK(system, ch, chEst, m, n, degree, packetSize, scheme=scheme, cfo=cfoMode, CFOmode=CFOmode)
            elif scheme == 'JBMOCZ':
                system = JBMOCZ(packetSize, zetaJ, Ns, Rj)
                sim = SIMULATORMOCZ(system, ch, chEst, m, n, degree, packetSize, Q, scheme=scheme, infoBits=packetSize, cfo=cfoMode, CFOmode=CFOmode)
            elif scheme == 'SBMOCZ':
                system = SBMOCZ(packetSize, zetsS, Ns, Rs)
                sim = SIMULATORMOCZ(system, ch, chEst, m, n, degree, packetSize, Q, scheme=scheme, infoBits=packetSize, cfo=cfoMode, CFOmode=CFOmode)
            elif scheme == 'DiZeT-CFO':
                system = JUTTEDfs(packetSize, zetaJ, Rj=Rj)
                sim = SIMULATORMOCZ(system, ch, chEst, m, n, degree, packetSize, Q, scheme=scheme, infoBits=packetSize, cfo=cfoMode, CFOmode=CFOmode)
            elif scheme == 'MJBMOCZ':
                system = JBMOCZ(packetSize, zetaJ, Ns, Rj, mPeak)
                sim = SIMULATORMOCZ(system, ch, chEst, m, n, degree, packetSize, Q, scheme=scheme, infoBits=packetSize, cfo=cfoMode, CFOmode=CFOmode)
            elif scheme == 'MJ-DiZeT-CFO':
                system = JUTTEDfs(packetSize, zetaJ, Rj=Rj, multiplePeak=True)
                sim = SIMULATORMOCZ(system, ch, chEst, m, n, degree, packetSize, Q, scheme=scheme, infoBits=packetSize, cfo=cfoMode, CFOmode=CFOmode)
            elif scheme == 'DiZeT-CFO-BCH':
                infoBits = packetSize - fecM * (fecT)
                system = JUTTEDfs(packetSize, zetaJ, Rj=Rj)
                sim = SIMULATORMOCZ(system, ch, chEst, m, n, degree, packetSize, Q, scheme=scheme, FEC='BCH', infoBits=infoBits, cfo=cfoMode, CFOmode=CFOmode)
            elif scheme == 'MJ-DiZeT-CFO-BCH':
                infoBits = packetSize - fecM * (fecT)
                system = JUTTEDfs(packetSize, zetaJ, Rj=Rj, multiplePeak=True)
                sim = SIMULATORMOCZ(system, ch, chEst, m, n, degree, packetSize, Q, scheme=scheme, FEC='BCH', infoBits=infoBits, cfo=cfoMode, CFOmode=CFOmode)

            for mode in modes:
                throughput, per, ber, maeH, goodput = [], [], [], [], []
                for load in LOAD:
                    if mode == 'SIC':
                        PER, BER, THROUGHPUT, MAE, MAE_count, GOODPUT = sim.simulator(load, noIter, sicMode=mode, uId=uId)
                        maeH.append( MAE / MAE_count )
                    else:
                        PER, BER, THROUGHPUT, GOODPUT = sim.simulator(load, noIter, sicMode=mode, uId=uId)   
                    throughput.append(THROUGHPUT/noIter)
                    per.append(PER/noIter)
                    ber.append(BER/noIter)
                    goodput.append(GOODPUT/noIter)
                np.savez_compressed(

                    os.path.join(save_dir, f'{scheme}_{mode}Load_{cfo}{CFOmode}_{l}.npz'),

                    MODE = mode,
                    xlabelVal = LOAD,
                    xlabel = 'LOAD',

                    THROUGHPUT = throughput,
                    BER = ber,
                    PER = per,
                    MAEH = maeH,
                    GOODPUT = goodput,

                    pktSize = packetSize,
                    Q = Q,
                    lenAC = lenAC,
                    accessCode = accessCode,
                    users = n,
                    slots = m,
                    degree = degree,
                    noIter = noIter,
                    uId = uId,
                    snr = SNR_dB,
                    CFOmode = CFOmode,
                    CFO = cfo
                )
                print(f"L-{l}, cfoMode-{cfo}, scheme-{scheme} mode-{mode} CFOmode-{CFOmode} done")