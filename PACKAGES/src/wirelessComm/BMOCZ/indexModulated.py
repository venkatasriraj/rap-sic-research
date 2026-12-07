"""
IM-MOCZ for L=1(block-fading channel) achieved using OFDM similar to JBMOCZ
- Let K be even.
- This is inspired from "Non-coherent OFDM-IM", where one jutted zero 
    for CFO estimation, while the combinations of jutter in other sector
    for index bits encoding.
NOTE: Find an algorithm to do CFO estimation and index bits

NOTE: Multiple jutted zeros reduces the BER at low SNR.
"""
import numpy as np, math
from .mocz import MOCZ

class IndexModulation(MOCZ):

    def __init__(self, K, S, zeta, Rj=None, Q=2):
        super().__init__(K, M=1, Q=Q)
        self.zetaJ = zeta
        if Rj != None:
            self.R = Rj 
        self.addBitsLen = int(np.log2(S))
        self.subCarriers = K//4
        self.activeSubCarrier = K//8
        self.bits_cluster = int(np.floor( math.log2( math.comb(self.subCarriers, self.activeSubCarrier) ) ))

# the encodeSubcarriers and decodeSubcarriers methods are inspired from 
# Noncoherent OFDM-IM based modulation.
    def encodeSubcarriers(self, msg):
        dec = self.bin2dec(msg)
        sumSC, k = 0, self.activeSubCarrier
        subcarriers = []
        for i in range(self.subCarriers-1, -1, -1):
            temp = math.comb(i, k)
            # print(f"Temp: {temp}, Sum:{sumSC}, dec: {dec}, comb:{temp}")
            if temp+sumSC <= dec:
                subcarriers.append(i)
                sumSC += temp
                k -= 1
        return np.array(subcarriers, dtype=int)[::-1]
# we might K//4 to the identified subsectors and always keep sector-0
# place these in the 2nd quadrant

    def decodeSubcarriers(self, subcarriers):
        total, k = 0, self.activeSubCarrier
        for sc in subcarriers:
            total += math.comb(sc, k)
            k -= 1
        decodedDec = self.dec2bin(total)
        msgEst = np.concatenate(([0]*(self.bits_cluster-len(decodedDec)), decodedDec), axis=None).astype(int)
        # print(f"Es: {msgEst}")
        if len(msgEst) == self.bits_cluster:
            return msgEst   
        return msgEst[-self.bits_cluster:]

    def zeroSelection(self, msg):
        indices = self.encodeSubcarriers(msg[:self.bits_cluster]) + self.subCarriers
        msgTx = msg[self.bits_cluster:]
        # print(msg, msg[:self.bits_cluster], msgTx)
        zeros = []
        print(f'Indices: {indices-self.subCarriers}, {indices}')
        for i in range(self.K):
            R = self.R * self.zetaJ if i in indices or i == 0 else self.R
            zeros.append( R**(2 * msgTx[i] - 1) * np.exp(1j*self.theta_K*i) )
        return np.asarray(zeros)

    def fractionalCFOcorrection(self, sigRx):
        Yo, Yi = self.fftCon(sigRx, self.Q)
        arr = np.zeros(self.Q)
        for q in range(self.Q):
            sumZeros = 0
            for k in range( self.K ):
                idx = (self.Q * k + q) 
                sumZeros += min( Yo[idx], Yi[idx] )
            arr[q] = sumZeros
        q_min = np.argmin(arr)
        theta_est = ( q_min / self.Q ) 
        M_theta = np.diag( np.exp( 1j*theta_est * np.arange(len(sigRx)) ) )
        return sigRx @ M_theta, theta_est

    def juttedDecoding(self, sigRx):
# fractional rotation offset correction
        Yo, Yi = self.fftCon(sigRx, self.Q)     
        arr = np.zeros(self.Q)
        for q in range(self.Q):
            sumZeros = 0
            for k in range( self.K ):
                idx = (self.Q * k + q) 
                sumZeros += min( Yo[idx], Yi[idx] )
            arr[q] = sumZeros
        q_min = np.argmin(arr)
        theta_est = ( q_min / self.Q )   

        arr = np.zeros(self.K)
        arrMax = np.zeros(self.K)
        for k in range(q_min, self.K*self.Q, self.Q):
            arr[k//self.Q] = min( Yi[k], Yo[k] )
            arrMax[k//self.Q] = max(Yi[k], Yo[k])
        idx = np.argsort(arr)[-(self.activeSubCarrier+1):]
        idx = np.sort(idx)
        distance = (idx[:, None] - idx)%self.K
        # print(f'idx: {idx}, {self.subCarriers}, {self.activeSubCarrier}')
        i, j = np.where((distance < self.K//2 + 2) & (distance >= self.subCarriers))
        # if len(i) == 0 and len(j) == 0:
        #     for k, a in enumerate(zip(arr, arrMax)):
        #         print(k, a)
        # else:
        #     print(np.min(distance[i, j]))
        # print(distance, distance[i, j])

        combinatorialIndex, marker = np.where(distance == np.min(distance[i, j]))
        # print((np.delete(idx, marker)-idx[marker])%self.K)
        # if np.all(np.sort((np.delete(idx, marker)-idx[marker])%self.K) != indices):
        #     for k, a in enumerate(zip(arr, arrMax)):
        #         print(k, a)
        # else:
        #     print('Decoded successfully')
        marker = np.argmin(idx[marker])
# the marker is identified as the integer CFO, for the received sequence
        phi_est = (marker + theta_est) * self.theta_K
        M_theta = np.diag( np.exp( 1j*phi_est * np.arange(len(sigRx)) ) )
# using the detected marker and the index jutted sectors, we estimate the 
# index bits transmitted
        indices = np.sort((np.delete(idx, marker)-idx[marker])%self.K)
        print(indices-self.subCarriers, indices)
        indexBits = self.decodeSubcarriers(indices)
        # indexBits = np.concatenate((np.zeros(len(self.bits_cluster-len(indexBits), indexBits))), axis=None) if len(indexBits) < self.bits_cluster else indexBits
        return sigRx @ M_theta, phi_est, indexBits

    def simulator(self, noIter, perParam, ch, Energy=None, FLAG='FS', noiseFlag=True):
        BER, PCR, PAPR, rotationEst = 0, 0, 0, 0
        E = self.K + ch.taps if Energy == None else Energy

        msgTx = np.random.randint(0, 2, self.K + self.bits_cluster)
        sigTx = self.coeffCon(msgTx)
        l2_norm = np.linalg.norm(sigTx, ord=2)
        sigTx = (sigTx / l2_norm) * np.sqrt(E)

        rotation = np.random.uniform(0, 2*np.pi)
        if FLAG == "FS":
            sigRx, _ = ch.frequencySelective(sigTx, noiseFlag)
        elif FLAG == "CFO":
            sigRx = ch.CFO(sigTx, rotation, noiseFlag)
    # rotation corrected
            sigRx, rotation_hat, indexBits = self.juttedDecoding(sigRx)
        elif FLAG == "AWGN":
            sigRx = ch.awgn(sigTx)
        elif FLAG == "FS_CFO":
            sigRx, _ = ch.frequencySelective(sigTx, noiseFlag, rotation)
    # rotation corrected
            sigRx, rotation_hat, indexBits  = self.juttedDecoding(sigRx)
# We need to write a method to identify the jutted zeros and decode IM bits 
        msgRx = self.fftDizet(sigRx, Q=2)
        msgRx = np.concatenate((indexBits, msgRx), axis=None)
        BER += perParam.ber(msgRx, msgTx)
        PCR += perParam.pcr(msgRx, msgTx)
        mae = np.min([np.abs(rotation-rotation_hat), np.abs(rotation - (2*np.pi-rotation_hat))])
        rotationEst += mae/rotation
        PAPR += perParam.PAPR(sigTx)
        return dict({
            'ber': BER/noIter,
            'pcr': PCR/noIter,
            'papr': PAPR/noIter,
            'rotationEst': rotationEst/noIter
        }) 