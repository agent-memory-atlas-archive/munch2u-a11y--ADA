"""Two trainable decisions. Only numerical observations go into the heads."""
import math
import torch
from torch import nn
from torch.nn import functional as F

def prior(p):
    # Summaries of activity that already exist in the live state at t-1.
    return [p['thought']['ready'],p['continuity']['admission'],
            sum(p['thought']['change']),p['reciprocal']['return_rms'] if 'reciprocal' in p else 0.,
            float(p['source']=='outside'),float(p['action']=='check')]

def opening(previous,contact,busy):
    return previous+[float(contact),busy/100.]

def finish(focus,role,previous):
    # No text, word ID, sensor name or implementation of an answer.
    return [math.log1p(focus['pull']),focus['alignment'],float('point' in focus),
            float(role=='report'),float(role=='inquire'),
            float(previous==[focus['axis'],focus['value']]),math.log1p(len(focus['used']))]

class Decision(nn.Module):
    def __init__(self,n,d):
        super().__init__()
        self.register_buffer('center',torch.zeros(n))
        self.register_buffer('scale',torch.ones(n))
        self.bias=nn.Parameter(torch.zeros(1))
        self.weight=nn.Parameter(torch.zeros(n))
        # Residual from the individual learner's active H, active C and slow C.
        # The archived numerical lessons have no saved per-pulse hidden tensors.
        self.local=nn.Parameter(torch.zeros(3*d))

    @torch.no_grad()
    def initialize(self,values):
        for field in ('center','scale','weight','bias'):
            x=getattr(self,field)
            x.copy_(x.new_tensor(values[field]))

    def logit(self,x):
        n=self.weight.numel()
        return self.bias+self.weight@x[:n]+self.local@x[n:]

    @torch.no_grad()
    def decide(self,measurements,state):
        x=self.weight.new_tensor(measurements)
        x=(x-self.center)/self.scale
        live=torch.cat([F.normalize(state[i][0],dim=0) for i in (5,1,6)])
        frame=torch.cat((x,live))
        p=self.logit(frame).sigmoid()
        decision=torch.bernoulli(p)
        return bool(decision.item()),float(p.item()),frame

    def lesson(self,x,target):
        z=self.logit(x.to(self.bias.device))
        return F.binary_cross_entropy_with_logits(z,torch.full_like(z,float(target)))

class ExpressionControl(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.verbalize=Decision(8,d)
        self.share=Decision(7,d)
