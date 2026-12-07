"""
NOTE: Modified implementation of J-BMOCZ
Template based jutted MOCZ implementation
Removal of mean and unit norm normalisation done before cross-correlation
"""
import numpy as np
from scipy.linalg import toeplitz
from .mocz import MOCZ

class JUTTED(MOCZ):

    def __init__(self, K, M=1, Q=32, zeta=1, Ns=128, Rj=None, mPeak=[0],
                 prepFlag=True):
        super().__init__(K, M, Q)
        self.zeta = zeta
        self.Ns = Ns
        self.mPeak = mPeak
        if Rj != None:
            self.R = Rj
        self.prepFlag = prepFlag
        self.zero_geometry = self.codebook_con() if len(mPeak) == 1 else self.codebookModified()
        self.template = self.templateCon()
        self.zeroCollection = self.zeroSet()

    def codebook_con(self):
        Ri, Ro = self.R**-1, self.R
        zero_geometry = [(Ri*self.zeta**-1, Ro*self.zeta) if k == 0 else (Ri*np.exp(1j*self.theta_K*k), Ro*np.exp(1j*self.theta_K*k)) for k in range(self.K)]
        return zero_geometry

    def codebookModified(self):
        zero_geometry = []
        for k in range(self.K):
            if k not in self.mPeak:
                Ri, Ro = self.R**-1, self.R
            else:
                Ri, Ro = (self.R*self.zeta)**-1, self.R*self.zeta
            zero_geometry.append( ( Ri * np.exp(1j*self.theta_K*k), Ro*np.exp(1j*self.theta_K*k) ) )
        return zero_geometry

    @staticmethod
    def prep(S):
        """ To make the metric invariant to fading gain, the coefficient 
        normalisation and the max-normalisation """
        v = S - S.mean()
        return v / (np.linalg.norm(v) + 1e-12)

    def templateCon(self):
        msg = np.ones(self.K, dtype=np.uint8)
        coeff = self.coeffCon(msg)
        template, _ = self.DTFT(coeff, resolution=self.Ns, omegaMode='zero')
        if self.prepFlag:
            return self.prep(np.abs(template))
        return np.abs(template)

    def rotationEst(self, sigRx):
        X, _ = self.DTFT(sigRx, resolution=self.Ns, omegaMode='zero')
        r = self.prep(np.abs(X)) if self.prepFlag else np.abs(X)
        C = np.fft.ifft( np.fft.fft(self.template)[None, :] * np.conjugate( np.fft.fft( r ) )[None, :], axis=1 )
        _, s = np.unravel_index(np.argmax(C), C.shape)

        phi_hat = 2 * np.pi * s / self.Ns
        sigRx_corrected = sigRx * np.exp(-1j * phi_hat * np.arange(len(sigRx)))
        return sigRx_corrected, phi_hat   

    def transmitterRAP(self, msgTx, ENERGY, fec=None):
        if fec != None:
            msgTx = fec.msgEncoding(msgTx)
        sigTx = self.coeffCon(msgTx)         
        l2_norm = np.linalg.norm(sigTx)
        return (sigTx / l2_norm) * ENERGY**0.5

    def receiverRAP(self, sigRx, CFO=False, fec=None):
        rotation_hat = 0
        if CFO:
            sigRx, rotation_hat = self.rotationEst(sigRx)
        msgRx = self.fftDizet(sigRx)
        if fec != None:
            msgRx = fec.msgDecoding(msgRx)
        return msgRx, rotation_hat, sigRx 
    
    def simulator(self, noIter, perParam, ch, Energy=None, FLAG='FS', noiseFlag=True, errorAnalysis=False, fec=None):
        if not errorAnalysis:
            BER, PCR, PAPR, rotationEst, rotation_hat = 0, 0, 0, 0, 1e-12
        else:
            BER, PCR = 0, 0
            errorDist, errorPosition = np.zeros(self.K+2, dtype=int), np.zeros(self.K+1, dtype=int)
        E = self.K+ch.taps if Energy == 'None' else Energy
        Q = int( np.ceil( (self.K+ch.taps) / self.K) )
        blockLen = self.K if fec == None else fec.B
        for _ in range(noIter):
            msgTx = np.random.randint(0, 2, blockLen)
            sigTx = self.transmitterRAP(msgTx, E, fec)

            rotation = np.random.uniform(0, 2*np.pi)
            if FLAG == "FS":
                sigRx, _ = ch.frequencySelective(sigTx, noiseFlag)
            elif FLAG == "CFO":
                sigRx = ch.CFO(sigTx, rotation, noiseFlag)
        # corrected signal
                sigRx, rotation_hat = self.rotationEst(sigRx)
            elif FLAG == "AWGN":
                sigRx = ch.awgn(sigTx)
            elif FLAG == "FS_CFO":
                sigRx, _ = ch.frequencySelective(sigTx, noiseFlag, rotation)
        # corrected signal
                sigRx, rotation_hat = self.rotationEst(sigRx)

            msgRx = self.fftDizet(sigRx, Q)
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