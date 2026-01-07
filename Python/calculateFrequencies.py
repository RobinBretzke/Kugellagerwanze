import numpy as np
#______________bearing parameters assumption___________


#[0]=D (pitch diameter), [1]=d (ball diameter), [2]=n (number of balls), [3]=theta (contact angle)

#Parameter shaft rotation in RPMs, returning ball pass frequency inner race
def BPFI(param,N):
	bpfi=((N/60)*param[2]/2)*(1+(param[1]/param[0])*np.cos(np.radians(param[3])))
	return bpfi

#Parameter shaft rotation in RPMs, returning ball pass frequency outer race
def BPFO(param,N):
	bpfo=((N/60)*(param[2]/2))*(1-(param[1]/param[0])*np.cos(np.radians(param[3])))
	return bpfo

#Parameter shaft rotation in RPMs, returning ball spin frequency
def BSF(param,N):
	bsf=(N/60)*(param[0]/param[1])*(1-((param[1]/param[0])*np.cos(np.radians(param[3])))^2)
	return bsf

#Parameter shaft rotation in RPMs, returning fundamental train frequency
def FTF(param,N):
	ftf=((1/2)*(N/60))*(1-((param[1]/param[0])*np.cos(np.radians(param[3]))))
	return ftf

def HARMONIC(N):
	return N/60


