"""
Coding based IRO estimation for MOCZ, by leveraging the error based estimation 
Assumtions: 
- No bit errors at the rx, e = [1,0,..,0] will be added to the codeword transmitted,
    by estimating the error position we identify the integer rotation 
    NOTE: The above analysis will not work, for t=0 g(x)=1 which means every 
    codeword and its cyclic shifts are codewords
- we need to consider code which correct upto one bit error

"""
import numpy as np
import itertools
import galois
import os
from wirelessComm import (
    BMOCZ, BCH, SlowFadingChannel, PerformanceParameters
)
m, t = 4, 1
K, Q =  2**m - 1, 32
L = np.arange(1, 2)
SNR_dB = np.arange(-5, 41, 50)
noIter = int(1e1)
bch = BCH(m, t)
# should enable t=0 condition in "genPolyBCH" method from BCH class

def conTsyndrome(t, H):
    Tsyn = {}
    codeSize = H.shape[1]
    for T in range(t+1):
        for pos in itertools.combinations(range(codeSize), T):
            e = galois.GF2.Zeros(codeSize)
            for p in pos:
                e[p] = 1
            synd = tuple(( e @ H.T ).tolist())
            Tsyn[synd] = e
    return Tsyn 

e0 = np.zeros(K, dtype=int)
e0[0] = 1

def rotationTable(t, H, e):

    pass

synTable = conTsyndrome(1, bch.H)
for l in L:
    ENERGY = l + K
    system = BMOCZ(K, PZrad=0)
    for snr in SNR_dB:
        noiseVar = 10**(-snr/10)
        ch = SlowFadingChannel(noiseVar, taps=l)
# noise is disabled to analyse the alogorithm in an ideal case
        for _ in range(noIter):
            infoTx = np.random.randint(0, 2, bch.B)
            msgTx = bch.msgEncoding(msgTx) + e0

            sigTx = system.coeffCon(msgTx)
            sigTx *= np.sqrt(ENERGY / np.abs(sigTx)**2)

            rotation = np.random.uniform(0, 2*np.pi)
            sigRx, h = ch.frequencySelective(sigTx, noiseFlag=False, rotation=rotation)

# fractional offset estimation using oversampled DiZeT decoder
            sigRxFRO = system.ffoEstCor(sigRx, Q)
            msgRx = system.fftDizet(sigRxFRO)

            synd = tuple((galois.GF2(msgRx) @ bch.H.T).tolist())
            e0Hat = synTable[synd]
            ind = np.where(e0Hat == 1)
            u = rotation//(2*np.pi/K)
            print(f'rotation: {np.round(rotation, 5)}, u: {u}'
                  f'\n  fractional rotation: {rotation-u}')
            print(f'    Estimated integer rotation: {ind}, {ind[0]==u}')
            codewordHat = np.roll(msgRx, -ind[0]) - e0
            infoRx = codewordHat[-bch.B:]