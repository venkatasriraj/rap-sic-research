"""
Template based IM-MOCZ for Even K

NOTE: The CFO "phi" rotates the zeros in clockwise direction, we estimate
    "phi_hat" in anti-clockwise direction. So we will be multiplying with 
    e^(j* phi_hat *n).
"""
import numpy as np
from .mocz import MOCZ

class IMTemplate(MOCZ):

    def __init__(self, K, S=1, zetaJ=1.15, Rj=None, Ns=128, factor=2,
                 initialAsymmetry=5, prepFlag=True):
        super().__init__(K, M=1)
        self.zetaJ = zetaJ
        if Rj != None:
            self.R = Rj
        self.Ns = Ns
        self.addBitsLen = int(np.log2(S))
        self.initialAsymmetry = initialAsymmetry
        self.factor = factor
        self.prepFlag = prepFlag
        self.template = self.templateCon()
        self.templateF = self.buildTemplateBankFFT(self.template)

    def zeroSelection(self, msg):
        indexBits = msg[:self.addBitsLen]
        codebookIndex = self.bin2dec(indexBits)
        msgTx = msg[self.addBitsLen:]
        zeros = []
        for i in range(self.K):
            R = self.R * self.zetaJ if i == 0 or i == (self.initialAsymmetry + 2*codebookIndex)  else self.R 
            zeros.append( R**(2 * msgTx[i] - 1) * np.exp(1j*self.theta_K*i) )
        return np.asarray(zeros)

    @staticmethod
    def prep(S):
        v = S - S.mean()
        return v / (np.linalg.norm(v) + 1e-12)

    def templateCon(self):
        template = {}
        for i in range(2**self.addBitsLen):
            indexBits = self.dec2bin(i)
            indexBits = np.append( np.zeros(self.addBitsLen - len(indexBits), dtype=np.uint8), indexBits ) if len(indexBits) < self.addBitsLen else indexBits
            msg = np.ones(self.K, dtype=np.uint8)
            coeff = self.coeffCon(np.append(indexBits, msg))
            temp, _ = self.DTFT(coeff, resolution=self.Ns, omegaMode='zero')  
            template[i] = self.prep(np.abs(temp)) if self.prepFlag else np.abs(temp)
        return template

    def buildTemplateBankFFT(self, templates):
        """ templates: dict{p: |DTFT| of all one messages with index p} """
        T = np.array([self.prep(templates[p]) for p in sorted(templates)])
        return np.fft.fft(T, axis=1)

    def joint_index_shift(self, rxTem, TF):
        """ circular cross-correlation of the received spectrum against all
         P templates and all Ns shifts done with one FFT """
        r = self.prep(rxTem) if self.prepFlag else rxTem
        C = np.fft.ifft( TF * np.conj(np.fft.fft(r))[None, :], axis=1 ).real
        p, s = np.unravel_index(np.argmax(C), C.shape)
        return int(p), int(s), C

    def jointEst(self, sigRx):
        X, _ = self.DTFT(sigRx, resolution=self.Ns, omegaMode='zero')
        p, s, C = self.joint_index_shift(np.abs(X), self.templateF)
        # r[n] = T[n+s] means rx is the template shifted by -s bins
        # k = -s % self.Ns
        return p, s, C

    def rotationEst(self, sigRx):
        indexEst, k, _ = self.jointEst(sigRx)
        phi_hat = 2 * np.pi * k / self.Ns
        # phi_hat = (phi_hat + np.pi) % (2 * np.pi) - np.pi
        sigRx_corrected = sigRx * np.exp(-1j * phi_hat * np.arange(len(sigRx)))
        return sigRx_corrected, phi_hat, indexEst

    def transmitterRAP(self, msgTx, ENERGY, fec=None):
        if fec != None:
            msgTx = fec.msgEncoding(msgTx)
        sigTx = self.coeffCon(np.asarray(msgTx, dtype=float))         
        l2_norm = np.linalg.norm(sigTx)
        return (sigTx / l2_norm) * ENERGY**0.5

    def receiverRAP(self, sigRx, CFO=False, fec=None):
        rotation_hat = 0
        if CFO:
            sigRx, rotation_hat, indexEst = self.rotationEst(sigRx)
        msgRx = self.fftDizet(sigRx)
        indexBits = self.dec2bin(indexEst)
        indexBits = np.append( np.zeros(self.addBitsLen - len(indexBits), dtype=np.uint8), indexBits ) if len(indexBits) < self.addBitsLen else indexBits
        msgRx = np.concatenate((indexBits, msgRx), axis=None)
        if fec != None:
            msgRx = fec.msgDecoding(msgRx)
        return msgRx, rotation_hat, sigRx 
    
    def simulator(self, noIter, perParam, ch, Energy=None, FLAG='FS', noiseFlag=True, errorAnalysis=False, fec=None):
        if not errorAnalysis:
            BER, PCR, PAPR, rotationEst, rotation_hat = 0, 0, 0, 0, 1e-12
        else:
            BER, PCR = 0, 0
            errorDist, errorPosition = np.zeros(self.K+2, dtype=int), np.zeros(self.K+1, dtype=int)
        E = self.K+ch.taps if Energy == None else Energy
        Q = int( np.ceil( (self.K+ch.taps) / self.K) )
        blockLen = self.K+self.addBitsLen if fec == None else fec.B
        for _ in range(noIter):
            msgTx = np.random.randint(0, 2, blockLen)
            sigTx = self.transmitterRAP(msgTx, E, fec)

            rotation = np.random.uniform(0, 2*np.pi)
            if FLAG == "FS":
                sigRx, _ = ch.frequencySelective(sigTx, noiseFlag)
            elif FLAG == "CFO":
                sigRx = ch.CFO(sigTx, rotation, noiseFlag)
        # corrected signal
                sigRx, rotation_hat, indexEst = self.rotationEst(sigRx)
            elif FLAG == "AWGN":
                sigRx = ch.awgn(sigTx)
            elif FLAG == "FS_CFO":
                sigRx, _ = ch.frequencySelective(sigTx, noiseFlag, rotation)
        # corrected signal
                sigRx, rotation_hat, indexEst = self.rotationEst(sigRx)

            msgRx = self.fftDizet(sigRx, Q)
            indexBits = self.dec2bin(indexEst)
            indexBits = np.append( np.zeros(self.addBitsLen - len(indexBits), dtype=np.uint8), indexBits ) if len(indexBits) < self.addBitsLen else indexBits
            msgRx = np.concatenate((indexBits, msgRx), axis=None)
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