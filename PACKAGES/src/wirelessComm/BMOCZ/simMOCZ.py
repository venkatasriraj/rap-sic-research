"""
Initially we considered block-fading channel(quasi-static) without CFO
    stage-2: Consider CFO for block-fading channel
    stage-3: consider frequency selective channel without CFO
    stage-4: consider frequency selective channel with CFO

Rotation affects on DPSK and MOCZ vary. For MOCZ rotation PHI causes the zeroes to rotate in
anti-clockwise direction. Depending on the scheme the method to reconstruct the signal varies. 

ACPC(31, 16) will be used for BMOCZ
We consider primitive BCH and ACPC, m = 5 and code can correct upto t=2 errors

We considered 2 CFO modes for simulation.
    CFOmode - 0: All users have same CFO for a frame
    CFOmode - 1: Each user may have distinct CFO for a frame;
                - It is reflected in frame build method.
"""
import numpy as np
from wirelessComm.FEC import ACPC, BCH

class SIMULATORMOCZ:

    def __init__(self, system, ch, chEst, slots=20, users=20, degree=2, pktSize=31, Q=32, maxIter=None,
                energy=None, scheme='BMOCZ', FEC=None, m=5, t=2, infoBits=16, cfo=False, CFOmode=0):
        self.system = system
        self.ch = ch
        self.chEst = chEst
        self.slots = slots
        self.users = users
        self.degree = degree
        self.pktSize = pktSize
        self.Q = Q
        self.maxIter = users * 2 if maxIter == None else maxIter
        self.energy = ch.taps + system.K if energy == None else energy
        self.scheme = scheme
        self.FEC = FEC
        self.m = m
        self.t = t
        self.chTaps = ch.taps
        self.code = None
        self.infoBits = infoBits
        self.CFO = cfo
        self.CFOmode = CFOmode
        # self.pilot = [1,0,1,0,1,0,1,0] if pilot == 'None' else pilot
        self.rng = np.random.default_rng()

# BAPM - binary access pattern matrix
# it contains m slots and details of users transmitted in a slot
    def genBAPM(self, activeUsers, userSlots):
        bapm, msg = {}, {}
# slot-set is used to create a list for a given slot by checking whether it is initialised or not
        SLOT = set()
        if self.FEC == 'ACPC':
            # K = self.pktSize - self.m * self.t
            self.code = ACPC(self.m, self.t)
        # elif self.FEC == 'None':
        #     K = self.pktSize
        elif self.FEC == 'BCH':
            # K = self.pktSize - self.m * (self.t + 1)
            self.code = BCH(self.m, self.t)
        for i in activeUsers:
            # if self.FEC != 'None':
            #     msgTx = np.random.randint(0, 2, self.code.B)
            #     msg[i] = self.code.msgEncoding(msgTx)
            # else:
            #     msg[i] = np.random.randint(0, 2, K)
            msg[i] = np.random.randint(0, 2, self.infoBits)
            slots = userSlots[i]
            for s in slots:
                if s in SLOT:
                    bapm[s] += [i]
                else:
                    bapm[s] = [i]
                    SLOT.add(s)
        # return dict(sorted(bapm.items(), reverse=False)), dict(sorted(msg.items(), reverse=False))  
        return bapm, msg

    def userSlotGen(self):
        userSlots = {}
        for i in range(self.users):
            userSlots[i] = self.rng.choice(self.slots, size=self.degree)
        # return dict(sorted(userSlots.items(), reverse=False)) 
        return userSlots

    def frameBuild(self, frameBAPM, msg):
        frame = {}
        key = frameBAPM.keys()
        h = self.ch.conRayleigh(self.users) if self.chTaps == 1 else self.ch.conMultitap(self.users)
        if self.CFO and self.CFOmode == 1:
            cfoUE = np.random.uniform(0, 2*np.pi, self.users)
# we will deactivate "cfoCount", for constant CFO it doesn't have an impact
        for m in range(self.slots):
            signal = self.ch.awgn_noise(self.pktSize+self.ch.taps)
            if m in key:
                slotUsers = frameBAPM[m]
                for u in slotUsers:
                    signalUE = np.convolve(self.system.transmitterRAP(msg[u], self.energy, self.code), h[u])
                    signal += self.ch.CFO(signalUE, cfoUE[u], noiseFlag=False, cfoCount=0) if self.CFOmode == 1 and self.CFO else signalUE
# we are considering constant-rotation CFO impairment at the receiver
            if self.CFOmode == 0 and self.CFO:
                cfoCount = 0
                rotation = np.random.uniform(0, 2*np.pi)
                signal = self.ch.CFO(signal, rotation, noiseFlag=False, cfoCount=0) #  cfoCount=cfoCount
                cfoCount += len(signal)
            frame[m] = signal 
        if self.CFO and self.CFOmode == 1:
            return frame, h, cfoUE
        elif self.CFO and self.CFOmode == 0:
            return frame, h, rotation
        return frame, h, None

    def frameParse(self, frame, frameBAPM, userSlotsGen):
# pktsInSlots - in which slots the packets are transmitted and sorts them based on packets transmitted in that slot
        pktsInSlots = {k:len(v) for k, v in frameBAPM.items()}
        pktsInSlots = dict( sorted( pktsInSlots.items(), key=lambda item: item[1] ) )
        interferencedSlots = list(pktsInSlots.keys())
        msgRx, h_hat, iterNo = {}, {}, 0
        while len(interferencedSlots) > 0 and iterNo < self.maxIter:
# this is used to reduce the simulation load by checking if there are any "SINGLETON" slots
            if 1 not in pktsInSlots.values():        
                return dict(sorted(msgRx.items(), reverse=False)), dict(sorted(h_hat.items(), reverse=False))
            slot = interferencedSlots[0]
# the slot is poped and the added if there are more than 1 packet in a slot
            interferencedSlots.remove(slot)
# this evaluation plays a role when we deactivate the above "SINGLETON" condition 
            if pktsInSlots[slot] == 1:
                iterNo += 1
# it has only one element in the slot - since we are only evaluating "SINGLETON" slots
# if not: we need to identify the userId from the "PACKET HEADER"
                userId = frameBAPM[slot][0] 
# we will be removing the userid after identifying the user since if it has multiple elements 
# it will always ouputs the same elements and it should also be removed from other slots
                uSlot = userSlotsGen[userId]
                pktsInSlots[slot] -= 1

# we identify the B_hat bits after CFO and error correction, the signal is reconstructed
# based on the estimated information bits (B_hat)
                pktRx, phiEst, sigRxCorrected = self.system.receiverRAP(frame[slot], self.CFO, self.code) 
# CFO estimation for MOCZ schemes varies unlike DPSK. For MOCZ, zeroes rotate counter-clockwise direction,
# while we estimate the CFO in clock-wise direction. To estimate the CFO in counter-clockwise direction, we consider
                phiEst = 2*np.pi - phiEst
# Coefficients reconstruction using the message decoded
                sigRecon = self.system.transmitterRAP(pktRx, self.energy, self.code)

                h_est = self.chEst.leastSquares(sigRxCorrected, sigRecon) if self.chTaps == 1 else self.chEst.multitapChEstLS(sigRecon, sigRxCorrected, self.chTaps)
                h_hat[userId] = h_est
                sigReconSIC = np.convolve(sigRecon, h_est)
                if self.CFO:
                    cfoCount = 0 # slot * (self.pktSize + 1)
# we consider the CFO corrected signal and reconstructed signal to estimate the block-fading channel
# For single-tap channel we may use the CFO-corrected signal or received signal, we need to appropriate
# signal for channel estimation
# y_r = h * x_r + w; received signal
# y_tilde = h * x_tilde + w; CFO corrected signal
                    
# we considered the CFO corrected signal and reconstructed signal without CFO
                    sigReconSIC = self.ch.CFO(sigReconSIC, phiEst, noiseFlag=False, cfoCount=cfoCount)
                
                for s in uSlot:
                    frameBAPM[s].remove(userId)
                    if s != slot and s in interferencedSlots:
                        frame[s] -= sigReconSIC  # sigRecon * h_est
                        pktsInSlots[s] -= 1
                        if pktsInSlots[s] < 1:
                            interferencedSlots.remove(s)
                msgRx[userId] = pktRx
            else:
                interferencedSlots += [slot]                
        # return dict(sorted(msgRx.items(), reverse=False)), dict(sorted(h_hat.items(), reverse=False))
        return msgRx, h_hat
    

    def frameParseNoSIC(self, frame, frameBAPM):
        pktsInSlots = {k:len(v) for k, v in frameBAPM.items()}
        pktsInSlots = dict( sorted( pktsInSlots.items(), key=lambda item: item[1] ) )
        interferencedSlots = list(pktsInSlots.keys())
        msg_hat = {}
        while 1 in pktsInSlots.values():
            slot = interferencedSlots[0]
            interferencedSlots.remove(slot)
            pktsInSlots[slot] -= 1
            userId = frameBAPM[slot][0]
            msg_hat[userId], _, _ = self.system.receiverRAP(frame[slot], self.CFO, self.code)
        # return dict(sorted(msg_hat.items(), reverse=False))
        return msg_hat

    def frameParseCSI(self, frame, frameBAPM, userSlotsGen, h, cfoUE):
        pktsInSlots = {k:len(v) for k, v in frameBAPM.items()}
        pktsInSlots = dict(sorted(pktsInSlots.items(), key = lambda item: item[1]))
        interferencedSlots = list(pktsInSlots.keys())
        msg_hat, iterNo = {}, 0
        while len(interferencedSlots) > 0 and iterNo < self.maxIter:
            if 1 not in pktsInSlots.values():
                return dict(sorted(msg_hat.items(), reverse=False))
            slot = interferencedSlots[0]
            interferencedSlots.remove(slot)
            if pktsInSlots[slot] == 1:
                iterNo += 1
                userId = frameBAPM[slot][0]
                uSlot = userSlotsGen[userId]
                pktsInSlots[slot] -= 1
                
                msg_hat[userId], phiEst, sigRxCorrected = self.system.receiverRAP(frame[slot], self.CFO, self.code)
                phiEst = 2*np.pi - phiEst
                
                sigRecon = self.system.transmitterRAP(msg_hat[userId], self.energy, self.code)

                sigReconSIC = np.convolve(sigRecon, h[userId])

                if self.CFO:
                    cfoCount = 0 # slot * (self.pktSize + 1)
                    cfo = cfoUE[userId] if self.CFOmode == 1 else cfoUE
                    # h_est = self.chEst.leastSquares(sigRxCorrected, sigRecon)
                    # sigReconSIC = self.ch.CFO(sigRecon * h_est, phiEst, noiseFlag=False, cfoCount=cfoCount)
                    sigReconSIC = self.ch.CFO(sigReconSIC, cfo, noiseFlag=False, cfoCount=cfoCount)

                for s in uSlot:
                    frameBAPM[s].remove(userId)
                    if s != slot and s in interferencedSlots:
                        frame[s] -= sigReconSIC # sigRecon * h[userId] # h[userId-1]
                        pktsInSlots[s] -= 1
                        if pktsInSlots[s] < 1:
                            interferencedSlots.remove(s)
            else:
                interferencedSlots += [slot]
        # return dict(sorted(msg_hat.items(), reverse=False))
        return msg_hat
    
    def simulator(self, load, noIter, sicMode = 'SIC', uId = 1):

        PER, BER, THROUGHPUT, MAE, MAE_count, GOODPUT = 0, 0, 0, 0, 1e-10, 0
        for _ in range(noIter):
            userSlotsGen = self.userSlotGen()
            # print(self.users, load, self.slots*load, self.slots)
            activeUsers = sorted( self.rng.choice(self.users, size=int(load*self.slots), replace=False) )
            
            frameBAPM, msg = self.genBAPM(activeUsers, userSlotsGen)
            frame, h, cfoUE = self.frameBuild(frameBAPM, msg)
            
            if sicMode == "SIC":
                pkt_hat, h_hat = self.frameParse(frame, frameBAPM, userSlotsGen)
                if uId in activeUsers:
                    mae_temp, count = self.maeh(h, h_hat, uId)
                    MAE += mae_temp
                    MAE_count += count
            elif sicMode == "noSIC":
                pkt_hat = self.frameParseNoSIC(frame, frameBAPM)
            elif sicMode == "CSI":
                pkt_hat = self.frameParseCSI(frame, frameBAPM, userSlotsGen, h, cfoUE)
            pcr, bcr_frame = self.pcr(pkt_hat, msg)
            PER += ( 1 - (pcr/len(activeUsers)) )
            BER += ( 1 - (bcr_frame / ( self.infoBits * len(activeUsers) )) )
            THROUGHPUT += pcr / self.slots
            GOODPUT += (pcr / self.slots) * (self.infoBits / self.energy)
        # print(f'Goodput: {GOODPUT}, {self.pktSize}, Thr:{THROUGHPUT}, {THROUGHPUT*self.infoBits/self.energy}, E:{self.energy}')
        if sicMode == "SIC":
            return PER, BER, THROUGHPUT, MAE, MAE_count, GOODPUT
        else:
            return PER, BER, THROUGHPUT, GOODPUT

    def pcr(self, msg_hat, msg):
        pcr, bcr = 0, 0
        for key, val in msg_hat.items():
            # print(msg[key], val)
            if np.all( val == msg[key] ):
                pcr += 1
            bcr += np.sum(val == msg[key])
        return pcr, bcr

    @staticmethod
    def maeh(h, h_hat, userId):
        if userId in h_hat.keys():
            # return abs(h[userId-1] - h_hat[userId])/abs(h[userId-1]), 1
            return np.sum(np.abs(h[userId] - h_hat[userId]))/np.sum(np.abs(h[userId])), 1
        else:
            return 0, 0