"""
We defined the class for high-order (or PMOCZ), where more than 
one bit of information is encoded onto the transmitted zero
- we will place an anchor in sector-0 and no data is transmitted unlike
    pilot-based PMOCZ
NOTE: include Gray code
"""
import numpy as np
from .mocz import MOCZ

class HighOrder(MOCZ):

    def __init__(self, K, blockLen=None, M=1, Q=32):
        super().__init__(K, M, Q)
        self.bkLen = int(np.log2(M))
        self.ckLen = 1
        self.maxBlockLength = (K - 1) * (self.bkLen + self.ckLen) if blockLen == None else blockLen
        self.zero_geometry = self.codebook_con()

    def codebook_con(self):
        Ro, Ri = self.R, self.R**-1
        zero = [[np.exp(1j * self.theta_K * int(self.M * 0.5))]]
        for k in range(1, self.K):
            zero_sector = []
            for m in range(self.M):
                zero_sector.append( ( Ri*np.exp(1j * self.theta_K * (k*self.M+m)), Ro*np.exp(1j * self.theta_K * (k*self.M+m)) ) )
            zero.append(zero_sector)
        return zero

    def zeroSelection(self, msg):
        """ We mapped the sectors using gray coding"""
        blockLen = self.bkLen + self.ckLen
        if self.maxBlockLength < (self.K - 1)*blockLen:
            msg = np.concatenate(([0]*( (self.K-1)*blockLen - self.maxBlockLength ), msg), axis=None)
        zeros = [self.zero_geometry[0][0]]
        for k in range(1, self.K):
            msgBlock = msg[blockLen*(k-1):blockLen*(k)]
            sector = self.bin2dec( self.binaryToGray( msgBlock[self.ckLen:self.ckLen+self.bkLen] ) )
            zeros.append( self.zero_geometry[k][sector][msgBlock[0]] )
        return np.asarray(zeros)

    def fftDizet(self, sigRx):
        """ While demapping the sector to bits we convert them from gray to binary """
        Y_eval, Y_ctr_eval = self.fftCon(sigRx, self.Q)
        msgEst = np.array([])
        for k in range(1, self.K):
            Y_eval_sub = Y_eval[k*self.Q*self.M: (k+1)*self.Q*self.M : self.Q]
            Y_ctr_eval_sub = Y_ctr_eval[k*self.Q*self.M: (k+1)*self.Q*self.M: self.Q]

            Y_min, Y_ctr_min = min(Y_eval_sub), min(Y_ctr_eval_sub)
            circleFlag = 1 if Y_min < Y_ctr_min else 0
            subSectorEst = np.argmin(Y_eval_sub) if circleFlag == 1 else np.argmin(Y_ctr_eval_sub)
            subSectorBits = self.grayToBinary( self.dec2bin( subSectorEst ) ) if subSectorEst != 0 else np.zeros(self.bkLen)
            if len(subSectorBits) != self.bkLen:
                subSectorBits = np.concatenate(([0]*(self.bkLen - len(subSectorBits)), subSectorBits), axis=None)
            msgEst = np.concatenate((msgEst, circleFlag, subSectorBits), axis=None)
        return np.asarray(msgEst, dtype=np.uint8)

    def rotationEstDIZET(self, sigRx):
        """No scaling vector as the pilot is placed on unit circle in sector-0.
        After the CFO correction using the pilot, we evaluate the signal on Ri and Ro circles."""
        N_fft = self.K * self.M * self.Q
        sigRxLen = len(sigRx)
        RX = np.abs( np.fft.ifft(sigRx, n=N_fft) )
        idx = np.argmin(RX)
        rotate_hat = np.pi * 2 * idx / N_fft - self.theta_K * int(self.M * 0.5)
        sigRx *= np.exp(1j * rotate_hat * np.arange(sigRxLen))
        return sigRx, np.abs(rotate_hat)
# np.asarray(self.fftDizet(sigRx), dtype=int)

    def transmitterRAP(self, msgTx, ENERGY, fec=None):
        if fec != None:
            msgTx = fec.msgEncoding(msgTx)
        sigTx = self.coeffCon(np.asarray(msgTx, dtype=int))         
        l2_norm = np.linalg.norm(sigTx)
        return (sigTx / l2_norm) * ENERGY**0.5

    def receiverRAP(self, sigRx, CFO=False, fec=None):
        rotation_hat = 0
        if CFO:
            sigRx, rotation_hat = self.rotationEstDIZET(sigRx)
        msgRx = self.fftDizet(sigRx)[-self.maxBlockLength:]
        if fec != None:
            msgRx = fec.msgDecoding(msgRx)
        return msgRx, rotation_hat, sigRx     

    def simulator(self, noIter, perParam, ch, Energy=None, FLAG='FS', noiseFlag=True, errorAnalysis=False, fec=None):
        if not errorAnalysis:
            BER, PCR, PAPR, rotationEst, rotation_hat = 0, 0, 0, 0, 1e-12
        else:
            BER, PCR = 0, 0
            errorDist, errorPosition = np.zeros(self.maxBlockLength+2, dtype=int), np.zeros(self.maxBlockLength+1, dtype=int)
        E = self.K+ch.taps if Energy == None else Energy
        Q = int( np.ceil( (self.K+ch.taps) / self.K) )
        msgLen = self.maxBlockLength if fec == None else fec.B
        for _ in range(noIter):
            msgTx = np.random.randint(0, 2, msgLen)
            sigTx = self.transmitterRAP(msgTx, E, fec)

            rotation = np.random.uniform(0, 2*np.pi)
            if FLAG == "FS":
                sigRx, _ = ch.frequencySelective(sigTx, noiseFlag)
            elif FLAG == "CFO":
                sigRx = ch.CFO(sigTx, rotation, noiseFlag)
        # corrected signal
                sigRx, rotation_hat = self.rotationEstDIZET(sigRx)
            elif FLAG == "AWGN":
                sigRx = ch.awgn(sigTx)
            elif FLAG == "FS_CFO":
                sigRx, _ = ch.frequencySelective(sigTx, noiseFlag, rotation)
        # corrected signal
                sigRx, rotation_hat = self.rotationEstDIZET(sigRx)
        
            msgRx = self.fftDizet(sigRx)[-self.maxBlockLength:]
            if fec != None:
                msgRx = fec.msgDecoding(msgRx)
            BER += perParam.ber(msgRx, msgTx)
            PCR += perParam.pcr(msgRx, msgTx)
            if not errorAnalysis:
                PAPR += perParam.PAPR(sigTx)
                mae = np.min([abs(rotation - rotation_hat), abs(rotation - (2*np.pi-rotation_hat))])
                rotationEst += mae/rotation
            else:
                errorDist[perParam.bitError(msgRx, msgTx)] += 1
                errorPosition[perParam.errorPos(msgRx, msgTx)] += 1
        if not errorAnalysis:
            return dict({
                    'ber': BER/noIter,
                    'pcr': PCR / noIter,
                    'papr': PAPR / noIter,
                    'rotationEst': rotationEst / noIter
            })
        else:
            return dict({
                'ber': BER/noIter,
                'pcr': PCR/noIter,
                'errorDist': errorDist,
                'errorPosition': errorPosition
            })