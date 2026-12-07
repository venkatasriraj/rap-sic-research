"""
Implementation of IM-MOCZ
S: number of subsectors a given sector is divided 

NOTE: 
- unable to detect peaks(due to asymmetry in constellation) in noise & 
    threshold should be function of SNR. 
- Identify the clusters of a peak such that the min and max index for 
    a cluster should be within "self.peakTol" limit.
- based on the distance between clusters we detect the addBits transmitted
"""
import numpy as np, math
from scipy.linalg import toeplitz
from .mocz import MOCZ

class IMMOCZ(MOCZ):

    def __init__(self, K, S=1, zetaJ=1.15, Rj=1.044, Ns=512, 
                 PZradius=1.25, thresh=0.6, initialAsymmetry=5):
        super().__init__(K, M=1)
        self.zero_geometry = self.codebook_con()
        self.zetaJ = zetaJ
        self.Ns = Ns
        self.R = Rj
        self.S = S
        self.threshold = thresh
        self.addBitsLen = int(math.log2(S))
        self.pilot = [-PZradius*self.R]
        self.initalAsymmetry = initialAsymmetry
# this is the tolerance to identify the peaks from zero index position
        self.tolerance = np.round((self.initalAsymmetry-1) * Ns / K) 
        self.peakTol = np.round(Ns/K)
        self.template = self.templateCon()

    def codebook_con(self):
        Ri, Ro = self.R**-1, self.R
        theta = 2 * np.pi / self.K
        return [(Ri*np.exp(1j*theta*k), Ro*np.exp(1j*theta*k)) for k in range(self.K)]

    # def coeffCon(self, msg):
    #     addBits = msg[:self.addBitsLen]
    #     subSector = self.bin2dec(addBits)
    #     msgTx = msg[self.addBitsLen:]
    #     zeroSelection = [self.zero_geometry[k][msgTx[k]]*np.exp(1j*self.theta_K*subSector) for k in range(self.K)]
    #     zeroSelection = np.concatenate((zeroSelection, self.pilot), axis=None)
    #     return self.toeplitz_iterator(zeroSelection)

    def ffoDecoder(self, y, Q):
        Yo, Yi = self.fftCon(y, Q)
        min_q = {}
        for q in range(Q * self.S):
            sumZeros = 0
            for k in range(self.K):
                idx = ( Q * self.S * k + q ) % len(Yo)
                sumZeros += min(Yi[idx], Yo[idx])
            min_q[q] = sumZeros
        q_est = min(min_q, key=min_q.get)
        msg_rx = ( 1 - np.sign( Yo[q_est::Q*self.S] - Yi[q_est::Q*self.S] ) )/2
        return q_est//Q, np.asarray(msg_rx, dtype=np.uint8)

    def fftSig(self, y):
        y1 = y[:self.K]
        y2 = np.pad( y[self.K:], (0, self.K - len(y[self.K:])), mode='constant' )
        return y1 + y2

    def PZfftCon(self, y):
        y_ctr = np.conjugate(y[::-1])

        scaling_vec = self.R**np.arange(len(y))
        y_scaled = y * scaling_vec
        y_ctr_scaled = y_ctr * scaling_vec

        y_fft = self.fftSig(y_scaled) if self.S == 1 else y_scaled
        y_ctr_fft = self.fftSig(y_ctr_scaled) if self.S == 1 else y_ctr_scaled

        Y_eval = np.abs( np.fft.ifft(y_fft, n=self.K*self.S) )
        Y_ctr_eval = np.abs( np.fft.ifft(y_ctr_fft, n=self.K*self.S) )
        return Y_eval, Y_ctr_eval

    def msgDecoder(self, y):
        Yo, Yi = self.PZfftCon(y)
        SubSec = np.zeros(self.S)
        for m in range(self.S):
            sumZeros = 0
            for k in range(self.K):
                idx = k*self.S + m
                sumZeros += min( Yo[idx], Yi[idx] )
            SubSec[m] = sumZeros
        minSubSec = np.argmin(SubSec)
        msgDecoded = ( 1 - np.sign(Yo[minSubSec::self.S] - Yi[minSubSec::self.S]) ) / 2
        return minSubSec, msgDecoded

    def imDecoder(self, y, Q):
        rotate_hat, mHat_pz = self.estRotation(y, Q, self.pilot)
        rotation_hat = rotate_hat - np.angle(self.pilot[0])
        rotationMatrix = np.diag( np.exp(-1j * rotation_hat * np.flip( np.arange(len(y)) ) ) )
        y_cfoCorrected = y @ rotationMatrix
        # msgSector_est, msg_rx = self.ffoDecoder(y_cfoCorrected, Q)
        msgSector_est, msg_rx = self.msgDecoder(y_cfoCorrected)
        if self.S == 1:
            return np.asarray(msg_rx, dtype=np.uint8), msgSector_est, rotation_hat
        addBitsEst = self.dec2bin(msgSector_est)
        if len(addBitsEst) != self.addBitsLen:
            addBitsEst = np.concatenate(([0]*(self.addBitsLen-len(addBitsEst)), addBitsEst), axis=None)
        msg_rx = np.concatenate((addBitsEst, msg_rx), axis=None)
        return np.asarray(msg_rx, dtype=np.uint8), msgSector_est, rotation_hat

    def simulatorPZbased(self, noIter, perParam, ch, Q=64):
        BER, PCR, PAPR, rotationEst, sectorEst, payloadEst = 0, 0, 0, 0, 0, 0
        blockLen = self.K + self.addBitsLen
        for _ in range(noIter):
            rotation = np.random.uniform(0, 2*np.pi)
            msgTx = np.random.randint(0, 2, blockLen)
            sector = self.bin2dec(msgTx[:self.addBitsLen])

            sigTx = self.coeffCon(msgTx)
            sigPower = np.mean(np.abs(sigTx)**2)
            sigTx /= np.sqrt(sigPower)

            sigRx = ch.transmit(sigTx, rotation)
            msgRx, sector_hat, rotation_hat = self.imDecoder(sigRx, Q)
            BER += perParam.ber(msgRx, msgTx)
            PCR += perParam.pcr(msgRx, msgTx)
            PAPR += self.PAPR(sigTx)
            rotationEst += abs(rotation - rotation_hat) / rotation
            sectorEst += 1 if sector_hat != sector else 0
            payloadEst += perParam.ber(msgRx[self.addBitsLen:], msgTx[self.addBitsLen:])
        return dict({
                'ber': BER/noIter,
                'pcr': PCR/noIter,
                'papr': PAPR/noIter,
                'rotationEst': rotationEst/noIter,
                'sectorEst': sectorEst/noIter,
                'payloadEst': payloadEst/noIter
        })

## --- Multiple jutted based IM-MOCZ

    def zeroSelection(self, msg):
        indexBits = msg[:self.addBitsLen]
        codebookIndex = self.bin2dec(indexBits)
        msgTx = msg[self.addBitsLen:]
        zeros = []
        for i in range(self.K):
            R = self.R * self.zetaJ if i == 0 or i == (self.initalAsymmetry + 2*codebookIndex)  else self.R # 
            zeros.append( R**(2 * msgTx[i] - 1) * np.exp(1j*self.theta_K*i) )
        return np.asarray(zeros)

    def templateCon(self):
        template = {}
        for i in range(2**self.addBitsLen):
            indexBits = self.dec2bin(i)
            indexBits = np.append( np.zeros(self.addBitsLen - len(indexBits), dtype=np.uint8), indexBits ) if len(indexBits) < self.addBitsLen else indexBits
            msg = np.ones(self.K, dtype=np.uint8)
            coeff = self.coeffCon(np.append(indexBits, msg))
            temp, _ = self.DTFT(coeff, resolution=self.Ns, omegaMode='zero')  
            template[i] = np.abs(temp) / np.max(np.abs(temp))
            # print(self.detectPeak(template[i]), 3 + 2*i)
        return template

    def circularClusters(self, idx):
        idx = np.unique(idx)
        if idx.size == 0:
            return []
        clusters = np.split(idx, np.flatnonzero(np.diff(idx) > self.tolerance) + 1 )

        if len(clusters) > 1 and (idx[0] + self.Ns - idx[-1]) <= self.peakTol:
            clusters[0] = np.concatenate((clusters[-1], clusters[0]))
            clusters.pop()
        # print(f'Idx: {idx}, tol: {self.tolerance}, {np.diff(idx)}')
        # print(f'Clusters: {clusters}, {np.flatnonzero(np.diff(idx) > self.tolerance) }')
        return clusters

    def detectPeak(self, sigRx):
        rxTemplate, _ = self.DTFT(sigRx, resolution=self.Ns, omegaMode='zero')
        rxTemplate = np.abs(rxTemplate) / np.max(np.abs(rxTemplate))
        idx = np.flatnonzero(rxTemplate > self.threshold)
        clusters = self.circularClusters(idx)[:2]
        indexEst = int( (np.round( (np.min(clusters[1]) - np.min(clusters[0])) * self.K / self.Ns) - self.initalAsymmetry)//2 )
        print(clusters, indexEst)
        # print((np.round(abs(np.min(clusters[0]) - np.min(clusters[1])) * self.K / self.Ns) - self.initalAsymmetry)//2)
        # peaks = np.argsort(rxTemplate[rxTemplate>self.threshold])
        # print(peaks, np.where(rxTemplate>self.threshold))
        # distance = abs(np.diff(peaks)[0]) * self.K / self.Ns
        # print(abs(np.diff(peaks)[0]))
        return indexEst, rxTemplate

    def rotationEst(self, sigRx):
        indexEst, rxTemplate = self.detectPeak(sigRx)
# after identifying the sector pick the template from M possible templates
        refTemplate = self.template[indexEst]
        row = np.concatenate((refTemplate[0], refTemplate[:0:-1]), axis=None)
        templateMatrix = toeplitz(refTemplate, row)
        innerPdt = rxTemplate @ templateMatrix
        indx = np.argmax(innerPdt)
        phi_hat = (2 * np.pi * indx / self.Ns) 
        sigRx_corrected = sigRx @ np.diag( np.exp(1j * phi_hat * ( np.arange(len(sigRx)) ) ) )
        return sigRx_corrected, phi_hat, indexEst

    def receiverRAP(self, sigRx, CFO=False, fec=None):
        rotation_hat = 0
        if CFO:
            sigRx, rotation_hat, indexEst = self.rotationEst(sigRx)
        msgRx = self.fftDizet(sigRx, Q=4) 
        indexBits = self.dec2bin(indexEst)
        indexBits = np.concatenate(np.zeros(self.addBitsLen-len(indexBits), dtype=np.uint8), indexBits)
        msgRx = np.concatenate((indexBits, msgRx), axis=None)
        if fec != None:
            msgRx = fec.msgDecoding(msgRx)
        return msgRx, rotation_hat, sigRx  
# we can decode the sector estimated from the first addBitsLen bits of the message

    def transmitterRAP(self, msgTx, ENERGY, fec=None):
        if fec != None:
            msgTx = fec.msgEncoding(msgTx)
        sigTx = self.coeffCon(msgTx)         
        l2_norm = np.linalg.norm(sigTx, ord=2) 
        sigTx = (sigTx / l2_norm) * np.sqrt(ENERGY)
        return sigTx
    
    def simulator(self, noIter, perParam, ch, Energy = None, FLAG='FS', noiseFlag=True, errorAnalysis=False):
        if not errorAnalysis:
            BER, PCR, PAPR, rotationEst, sectorEst, payloadEst = 0, 0, 0, 0, 0, 0
        else:
            BER, PCR = 0, 0
            errorDist, errorPosition = np.zeros(self.K+self.addBitsLen+2, dtype=int), np.zeros(self.K+self.addBitsLen+1, dtype=int)
        blockLen = self.K + self.addBitsLen
        ENERGY = self.K + ch.taps if Energy == None else Energy
        Q = int( np.ceil( (self.K+ch.taps) / self.K) )
        for _ in range(noIter):
            msgTx = np.random.randint(0, 2, blockLen)
            sector = self.bin2dec(msgTx[:self.addBitsLen])

            sigTx = self.transmitterRAP(msgTx, ENERGY)

            rotation = np.random.uniform(0, 2*np.pi)
            if FLAG == 'FS':
                sigRx, _ = ch.frequencySelective(sigTx, noiseFlag)
            elif FLAG == "CFO":
                sigRx = ch.CFO(sigTx, rotation, noiseFlag)
                # corrected signal
                sigRx, rotation_hat, index_hat = self.rotationEst(sigRx)
            elif FLAG == "AWGN":
                sigRx = ch.awgn(sigTx)
            elif FLAG == "FS_CFO":
                sigRx, _ = ch.frequencySelective(sigTx, noiseFlag, rotation)
                sigRx, rotation_hat, index_hat = self.rotationEst(sigRx)
            
            msgRx = self.fftDizet(sigRx, Q=4) 
            indexBits = self.dec2bin(index_hat)
            print(indexBits)
            indexBits = np.concatenate(np.zeros(self.addBitsLen-len(indexBits), dtype=np.uint8), indexBits)
            msgRx = np.concatenate((indexBits, msgRx), axis=None)
            
            BER += perParam.ber(msgRx, msgTx)
            PCR += perParam.pcr(msgRx, msgTx)
            if not errorAnalysis:
                PAPR += perParam.PAPR(sigTx)
                mae = np.min([abs(rotation - rotation_hat), abs(rotation - (2*np.pi-rotation_hat))])
                rotationEst += mae/rotation
                sectorEst += 1 if index_hat != sector else 0
                payloadEst += perParam.ber(msgRx[self.addBitsLen:], msgTx[self.addBitsLen:])
            else:
                errorDist[perParam.bitError(msgRx, msgTx)] += 1
                errorPosition[perParam.errorPos(msgRx, msgTx)] += 1
        if not errorAnalysis:
            return dict({
                'ber': BER/noIter,
                'pcr': PCR/noIter,
                'papr': PAPR/noIter,
                'rotationEst': rotationEst/noIter,
                'sectorEst': sectorEst/noIter,
                'payloadEst': payloadEst/noIter
            })
        else:
            return dict({
                'ber': BER/noIter,
                'pcr': PCR/noIter,
                'errorDist': errorDist,
                'errorPosition': errorPosition
            })