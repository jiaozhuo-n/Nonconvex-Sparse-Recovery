"""Pinned author architectures adapted to the shared sparse-error observation."""
from pathlib import Path
import ast,types,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import init
from block_models import definitions, rows, image

HERE=Path(__file__).resolve().parent
METHODS = ('istanetplus', 'ampnet', 'qista', 'tista', 'alista', 'hyperlista')
LABELS=dict(istanetplus='ISTA-Net+',tista='TISTA',alista='ALISTA',opinenetplus='OPINE-Net+',ampnet='AMP-Net',coast='COAST',istanetpp='ISTA-Net++',fistanet='FISTA-Net',hyperlista='HyperLISTA',qista='QISTA-ImageNet',alepom='ALePOM',proposed='Proposed')
ADAPTATIONS={m:['Fixed shared 128-by-256 DCT sensing operator; signed normalized sparse-error target; same BSDS training and validation data.'] for m in METHODS}
ADAPTATIONS['istanetplus']+=['Author nine-stage ISTA-Net+ architecture retained; geometric constants changed from 33/1089 to 16/256.','Fixed least-squares initialization fitted on training targets and actual observations only.','Retain published 0.01-weight symmetric-transform training penalty; select checkpoints by validation sparse-error MSE.']
def ls_initialization(phi):
 data=torch.load(HERE/'data/shared_data.pt',map_location='cpu',weights_only=True)
 y=rows(data['observed']);x=F.unfold(data['target'],16,stride=16).transpose(1,2).reshape(-1,256)
 return torch.linalg.lstsq(y.double(),x.double()).solution.T.float().to(phi.device)
class ISTAPlus(nn.Module):
 def __init__(self,phi):
  super().__init__();source=definitions(HERE/'vendor/istanetplus/Train_CS_ISTA_Net_plus.py',geometry=True)
  self.network=source.ISTANetplus(9);self.register_buffer('phi',phi.clone());self.register_buffer('Q',ls_initialization(phi));self.sym=[]
 def forward(self,y):
  x,self.sym=self.network(rows(y),self.phi,self.Q)
  return image(x,y)
 def training_loss(self,target):
  return (self.output-target).square().mean()+.01*sum(s.square().mean() for s in self.sym)
def make_model(method, phi):
    constructors = {"istanetplus": ISTAPlus, "ampnet": AMPNet, "qista": QISTA,
                    "tista": TISTA, "alista": ALISTA, "hyperlista": HyperLISTA}
    model = constructors[method](phi).to(phi.device)
    if hasattr(model, "training_loss"):
        def remember(module, inputs, output):
            module.output = output
        model.register_forward_hook(remember)
    return model



class ALISTA(nn.Module):
 """PyTorch transcription of author models/ALISTA.py and shrink_ss."""
 def __init__(self,phi,layers=16):
  super().__init__();self.layers=layers
  self.register_buffer('phi',phi.clone());self.register_buffer('W',phi.T/phi.square().sum(0)[:,None])
  scale=float(torch.linalg.matrix_norm(self.W@phi,ord=2))*1.001
  self.alpha=nn.Parameter(phi.new_full((layers,),1/scale));self.theta=nn.Parameter(phi.new_full((layers,),.1/1.001))
 def forward(self,y):
  b=rows(y);x=b.new_zeros(len(b),256)
  for t in range(self.layers):
   z=x+self.alpha[t]*((b-x@self.phi.T)@self.W.T)
   percent=min((t+1)*1.2,13.);index=int(round((1-percent/100)*255))
   cutoff=z.abs().sort(dim=1).values[:,index:index+1]
   unshrunk=(z.abs()>cutoff)&(z.abs()>self.theta[t])
   x=torch.where(unshrunk,z,z.sign()*F.relu(z.abs()-self.theta[t]))
  return image(x,y)
ADAPTATIONS['alista']+=['Faithful PyTorch transcription of author TensorFlow ALISTA recurrence; 16 stages, scalar learned alpha/theta, and original support-selection schedule 1.2 percent per stage capped at 13 percent.','For row-orthonormal H, the analytic backprojection rows are H[:,j]^T/||H[:,j]||^2, the closed-form solution of the author quadratic program; learned steps start at 1/(1.001*||B H||_2) to respect this operator normalization.']

class TISTA(nn.Module):
 """Author TISTA recurrence with stable Bernoulli-Gaussian posterior algebra."""
 def __init__(self,phi,layers=12):
  super().__init__();self.layers=layers;self.register_buffer('phi',phi.clone());self.register_buffer('W',torch.linalg.pinv(phi))
  data=torch.load(HERE/'data/shared_data.pt',map_location='cpu',weights_only=True)
  x=F.unfold(data['target'],16,stride=16).transpose(1,2).reshape(-1,256);b=rows(data['observed'])
  p=float((x!=0).float().mean());a2=float(x[x!=0].square().mean());sigma2=float((b-x@phi.detach().cpu().T).square().mean())
  self.register_buffer('p',phi.new_tensor(p));self.register_buffer('a2',phi.new_tensor(a2));self.register_buffer('sigma2',phi.new_tensor(sigma2))
  self.register_buffer('taa',phi.square().sum());self.register_buffer('tww',self.W.square().sum())
  self.gamma=nn.Parameter(phi.new_ones(layers))
 def forward(self,y):
  b=rows(y);x=b.new_zeros(len(b),256);m=len(self.phi);n=256
  for gamma in self.gamma:
   residual=b-x@self.phi.T
   v2=((residual.square().sum(1,keepdim=True)-m*self.sigma2)/self.taa).clamp_min(1e-9)
   tau=(v2/n*(n+(gamma.square()-2*gamma)*m)+gamma.square()*self.tww*self.sigma2/n).clamp_min(1e-9)
   r=x+gamma*(residual@self.W.T)
   log_odds=torch.log(self.p/(1-self.p))+.5*torch.log(tau/(self.a2+tau))+r.square()*self.a2/(2*tau*(self.a2+tau))
   x=r*self.a2/(self.a2+tau)*torch.sigmoid(log_odds)
  return image(x,y)
ADAPTATIONS['tista']+=['Author 12-stage residual-variance estimator and trainable gamma recurrence retained; end-to-end training replaces the original incremental-depth schedule under the shared training budget.','Bernoulli-Gaussian prior and interference variance estimated from training pairs only; no test sparsity or true support is supplied.','Evaluate posterior odds in log space; assign the positive variance floor intended by the upstream non-inplace clamp.']


class AMPNet(nn.Module):
 def __init__(self,phi):
  super().__init__();source=definitions(HERE/'vendor/ampnet/train_AMP_Net_BM.py',extra={'Module':nn.Module},geometry=True)
  self.network=source.AMP_net_Deblock(9,phi.detach().cpu().numpy());self.network.A.requires_grad_(False)
  self.register_buffer('phi',phi.clone());self.register_buffer('gram',phi.T@phi);self.register_buffer('eye',torch.eye(256,device=phi.device))
 def forward(self,y):
  net=self.network;b=rows(y).T;x=net.Q@b
  for i in range(net.layer_num):
   step=getattr(net,'step_'+str(i+1));z=x+step*self.phi.T@(b-self.phi@x)
   noise=net.denoisers[i](x);x=z-(step*self.gram-self.eye)@noise
   full=image(x.T,y);full=full-net.deblocks[i](full.squeeze(1)).unsqueeze(1)
   x=F.unfold(full,16,stride=16).transpose(1,2).reshape(-1,256).T
  return image(x.T,y)
ADAPTATIONS['ampnet']+=['Use author nine-stage AMP-Net-BM with every denoiser, deblocker, learned step, and learned backprojection Q retained.','Sampling A is frozen to the common sensor; full-image deblocking uses consistent per-photograph block assembly.']


class QISTAStage(nn.Module):
 def __init__(self):
  super().__init__();self.step=nn.Parameter(torch.tensor(.1));self.alpha=nn.Parameter(torch.tensor(1e-5));self.beta=nn.Parameter(torch.tensor(1.))
  channels=(1,32,32,32,32,32,32,32,1)
  self.convs=nn.ModuleList(nn.Conv2d(channels[i],channels[i+1],3,padding=1,bias=False) for i in range(8))
  for layer in self.convs:nn.init.xavier_uniform_(layer.weight)
 def forward(self,x,back,phi,Q):
  b,_,h,w=x.shape
  xr=F.unfold(x,16,stride=16).transpose(1,2).reshape(-1,256);br=F.unfold(back,16,stride=16).transpose(1,2).reshape(-1,256)
  grad=xr-self.step*(xr@phi.T@Q)+self.step*br
  vin=F.fold(grad.reshape(b,-1,256).transpose(1,2),(h,w),16,stride=16);f=vin
  for layer in self.convs[:3]:f=F.relu(layer(f))
  f=self.convs[3](f);threshold=self.alpha/(.1+f.abs()).sqrt();st=f.sign()*F.relu(f.abs()-threshold)
  def synth(t):
   for layer in self.convs[4:7]:t=F.relu(layer(t))
   return self.convs[7](t)
  return vin+self.beta*synth(st-f),synth(f)-vin
class QISTA(ISTAPlus):
 def __init__(self,phi):
  nn.Module.__init__(self);self.register_buffer('phi',phi.clone());self.Q=nn.Parameter(phi.clone());self.stages=nn.ModuleList(QISTAStage() for _ in range(9));self.sym=[]
 def forward(self,y):
  back=image(rows(y)@self.Q,y);x=back;self.sym=[]
  for stage in self.stages:x,s=stage(x,back,self.phi,self.Q);self.sym.append(s)
  return x
ADAPTATIONS['qista']+=['Faithful PyTorch transcription of author TensorFlow train.py: nine eight-convolution stages; q=0.5, epsilon=0.1, learned alpha/beta/step, learned backprojection, and 0.01 symmetry penalty.','Only sampling is frozen; learned synthesis/backprojection is retained. Geometry is adapted from 32/64 to 16/32 with consistent block order.','Author biases are allocated but never added in TensorFlow forward; equivalent PyTorch convolutions therefore omit biases.']

def support_shrink(z,theta,p):
 magnitude=z.abs();ordered=magnitude.sort(dim=1).values
 if not torch.is_tensor(p):p=z.new_full((len(z),),float(p))
 else:p=p.expand(len(z)).reshape(-1)
 rank=(1-p.clamp(0,1))*(z.shape[1]-1);lo=rank.floor().long();hi=rank.ceil().long()
 left=ordered.gather(1,lo[:,None]);right=ordered.gather(1,hi[:,None])
 cutoff=left+(right-left)*(rank-lo).unsqueeze(1);keep=((magnitude>=cutoff)&(magnitude>=theta)).detach()
 return torch.where(keep,z,z.sign()*F.relu(magnitude-theta))
class HyperLISTA(nn.Module):
 def __init__(self,phi):
  super().__init__();source=definitions(HERE/'vendor/hyperlista/models/adaptive_mm_alista.py',extra={'shrink':lambda x,t:x.sign()*F.relu(x.abs()-t),'shrink_ss':support_shrink},replacements={'(l1_pinv_b / approx_l1_err).log()':'(l1_pinv_b / approx_l1_err.clamp_min(1e-20)).log()'})
  a=phi.detach().cpu().numpy();w=a/np.square(a).sum(0,keepdims=True)
  self.network=source.AdaptiveMMALISTA(a,w,None,None,16,.1,approx=True,approx_support=True,approx_ss=True,mag_ratio=.01,learn_step_size=False)
  step=1/(1.001*float(np.linalg.norm(w.T@a,ord=2)))
  self.network.gamma=[step]*16
  with torch.no_grad():self.network.c_beta.fill_(.001);self.network.c_theta.fill_(.01);self.network.c_ss.fill_(.1)
 def forward(self,y):return image(self.network(rows(y)),y)
ADAPTATIONS['hyperlista']+=['Use the author 16-stage AdaptiveMMALISTA implementation with its no-ground-truth approximation flags approx=True, approx_support=True, approx_ss=True.','Retain pseudoinverse residual-error approximation, adaptive threshold, estimated-support momentum, and adaptive support selection; normalize the fixed step to 1/(1.001*||B H||_2) for this operator.','Fix magnitude-ratio support tolerance at 0.01; select only c_beta, c_theta and c_ss using validation MSE, without gradient training or test consultation.','Use the author 11-by-11-by-21 coefficient grid, evaluated on all validation crops.','Provide a numerically safe floor in the approximate-error logarithm; compute the author linear row-wise quantile without the quadratic cross-batch quantile temporary.']
