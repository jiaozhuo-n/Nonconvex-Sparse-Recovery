"""Author architectures adapted explicitly to the shared sparse-error task."""
from pathlib import Path
from collections import OrderedDict
import ast,types,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import init
from block_models import definitions, rows, image, blocks

HERE=Path(__file__).resolve().parent
METHODS = ('rkccsnet', 'ffdnet', 'scsnet', 'admmcsnet', 'mrccsnet', 'casnet', 'lapran', 'dpanet', 'drunet')
LABELS=dict(rkccsnet='RK-CCSNet',ffdnet='FFDNet',scsnet='SCSNet',admmcsnet='ADMM-CSNet',dpunet='DPUNet',mrccsnet='MR-CCSNet',casnet='CASNet',drunet='DRUNet',lapran='LAPRAN',dpanet='DPA-Net',alepom='ALePOM',proposed='Proposed')
ADAPTATIONS={m:['Same fixed 128-by-256 high-frequency DCT operator; same normalized signed sparse-error targets, BSDS crops, Kodak24 observations and final clipping.','Task adaptation, not the original paper benchmark or its published pretrained scores.'] for m in METHODS}



class Sensed(nn.Module):
 def __init__(self,phi):super().__init__();self.register_buffer('phi',phi.clone())
 def backproject(self,y):return image(rows(y)@self.phi,y)

class RKCCSNet(Sensed):
 def __init__(self,phi):
  super().__init__(phi);source=definitions(HERE/'vendor/rkccsnet/models/rkccsnet.py');net=source.RKCCSNet(.5)
  self.head=net.head;self.body=net.body;self.tail=net.tail
  self.Q=nn.Parameter(phi.T.clone())
 def forward(self,y):
  initial=image(rows(y)@self.Q.T,y);x=self.head(initial)
  return self.tail(self.body(x)+x)+initial
ADAPTATIONS['rkccsnet']+=['Retain all eight author Runge-Kutta blocks, channel width 64, learned mixing coefficients and global residual.','Replace the native learned convolutional acquisition and reshape initializer with the shared fixed sensor and learned 256-by-128 backprojection; no extra measurements are acquired.']

class FFDNet(Sensed):
 def __init__(self,phi):
  super().__init__(phi);layers=[nn.Conv2d(5,64,3,padding=1),nn.ReLU()]
  for _ in range(13):layers.extend([nn.Conv2d(64,64,3,padding=1),nn.ReLU()])
  layers.append(nn.Conv2d(64,4,3,padding=1));self.network=nn.Sequential(*layers)
  for m in self.modules():
   if isinstance(m,nn.Conv2d):nn.init.orthogonal_(m.weight);nn.init.zeros_(m.bias)
  data=torch.load(HERE/'data/shared_data.pt',map_location='cpu',weights_only=True)
  back=image(rows(data['observed'])@phi.detach().cpu(),data['observed'])
  self.register_buffer('sigma',phi.new_tensor(float((back-data['target']).square().mean().sqrt())))
 def forward(self,y):
  initial=self.backproject(y);sub=F.pixel_unshuffle(initial,2);noise=self.sigma.expand(len(y),1,*sub.shape[-2:])
  return F.pixel_shuffle(self.network(torch.cat((sub,noise),1)),2)
ADAPTATIONS['ffdnet']+=['PyTorch transcription of author grayscale MATLAB model_init_FFDNet_gray.m: pixel-unshuffle/shuffle, fifteen 3-by-3 convolution layers, 64 features, noise map, no batch normalization.','Apply the network to H-transpose y and predict the normalized sparse error. Noise-map value is the RMS discrepancy of that proxy on training pairs only; it remains fixed for validation and testing.']

class SCSRefinement(nn.Module):
 def __init__(self):
  super().__init__();layers=[nn.Conv2d(1,128,3,padding=1),nn.ReLU(),nn.Conv2d(128,32,1),nn.ReLU()]
  for _ in range(13):layers.extend([nn.Conv2d(32,32,3,padding=1),nn.ReLU()])
  layers.extend([nn.Conv2d(32,128,1),nn.ReLU(),nn.Conv2d(128,1,3,padding=1)])
  self.body=nn.Sequential(*layers)
 def forward(self,x):return x+self.body(x)
class SCSNet(Sensed):
 def __init__(self,phi):
  super().__init__(phi);self.ends=(3,13,26,51,77,103,128);starts=(0,)+self.ends[:-1]
  self.initializers=nn.ParameterList([nn.Parameter(phi[a:b].T.clone()) for a,b in zip(starts,self.ends)])
  self.refiners=nn.ModuleList(SCSRefinement() for _ in self.ends);self.initials=[];self.predictions=[]
 def forward(self,y):
  b=rows(y);acc=torch.zeros_like(b[:,:1]).expand(-1,256);self.initials=[];self.predictions=[];start=0
  for end,Q,net in zip(self.ends,self.initializers,self.refiners):
   acc=acc+b[:,start:end]@Q.T;initial=image(acc,y);self.initials.append(initial);self.predictions.append(net(initial));start=end
  return self.predictions[-1]
 def training_loss(self,target):return sum((v-target).square().mean() for v in self.initials+self.predictions)
ADAPTATIONS['scsnet']+=['PyTorch transcription of author SCSNet_init.m simultaneous-training architecture: seven cumulative measurement groups, seven learned linear initializers, seven complete 17-convolution residual refiners; native 128/32 feature widths retained.','Native cumulative rates [1,5,10,20,30,40,50] percent become [3,13,26,51,77,103,128] common sensing rows for 16-by-16 blocks. Retain losses on all seven initial and refined outputs. Learned acquisition is fixed to the shared sensor.']

class PiecewiseLinear(nn.Module):
 def __init__(self):
  super().__init__();self.slopes=nn.Parameter(torch.ones(128,102));self.biases=nn.Parameter(torch.zeros(128))
  with torch.no_grad():self.slopes[:,:51].zero_()
  self.register_buffer('points',torch.linspace(-1,1,101))
 def forward(self,x):
  old=x.shape;flat=x.permute(0,2,3,1).reshape(-1,128)
  beta=torch.cat((self.biases[:,None],self.biases[:,None],torch.cumsum((self.points[1:]-self.points[:-1])*self.slopes[:,1:-1],1)+self.biases[:,None]),1)
  knots=torch.cat((self.points[:1],self.points));idx=torch.searchsorted(self.points,flat.contiguous(),right=True)
  cs=torch.arange(128,device=x.device)[None,:]
  value=beta[cs,idx]+(flat-knots[idx])*self.slopes[cs,idx]
  return value.reshape(old[0],old[2],old[3],128).permute(0,3,1,2)
class ADMMCSNet(Sensed):
 def __init__(self,phi):
  super().__init__(phi);self.rho=nn.Parameter(torch.tensor(.1));self.gamma=nn.Parameter(torch.tensor(1.))
  self.analysis=nn.Conv2d(1,128,5,padding=2);self.synthesis=nn.Conv2d(128,1,5,padding=2);self.pwl=PiecewiseLinear()
  nn.init.normal_(self.analysis.weight,std=.025);nn.init.normal_(self.synthesis.weight,std=.025)
 def forward(self,y):
  b=rows(y);back=b@self.phi;rho=self.rho.clamp_min(1e-6)
  def solve(v):return v+(back-(v@self.phi.T)@self.phi)/(1+rho)
  x=image(back/(1+rho),y);v=x-self.synthesis(self.pwl(self.analysis(x)));dual=self.gamma*(x-v)
  for _ in range(9):
   x=image(solve(blocks(v-dual)),y);z=x+dual;v=z-self.synthesis(self.pwl(self.analysis(z)));dual=dual+self.gamma*(x-v)
  output=image(solve(blocks(v-dual)),y)
  return output+self.backproject(y)-image((blocks(output)@self.phi.T)@self.phi,y)
ADAPTATIONS['admmcsnet']+=['Retain author ten shared ADMM shrinkage stages plus final reconstruction, 128 analysis channels, 5-by-5 filters, learned rho/gamma and 101-knot per-channel piecewise-linear activation.','Replace MRI Fourier-mask solves with the exact row-orthonormal real-sensor linear solve and the author final exact measurement-consistency projection. Use real convolutions for signed real sparse errors.','The PWL uses an equivalent searchsorted/gather evaluation instead of the author quadratic breakpoint temporary; its outputs and gradients are cross-checked against the author helper. A positive 1e-6 rho floor prevents a singular penalty.']

class DRUNet(Sensed):
 def __init__(self,phi):
  super().__init__(phi);base=definitions(HERE/'vendor/drunet/models/basicblock.py')
  source=definitions(HERE/'vendor/drunet/models/network_unet.py',extra={'B':base})
  self.network=source.UNetRes(in_nc=2,out_nc=1,nc=[64,128,256,512],nb=4,act_mode='R',downsample_mode='strideconv',upsample_mode='convtranspose')
  data=torch.load(HERE/'data/shared_data.pt',map_location='cpu',weights_only=True);back=image(rows(data['observed'])@phi.detach().cpu(),data['observed'])
  self.register_buffer('sigma',phi.new_tensor(float((back-data['target']).square().mean().sqrt())))
 def forward(self,y):
  x=self.backproject(y);return self.network(torch.cat((x,self.sigma.expand(len(y),1,*x.shape[-2:])),1))
ADAPTATIONS['drunet']+=['Use the complete author grayscale DRUNet UNetRes: 64/128/256/512 channels, four residual blocks per scale, three down/up stages and noise-map input.','Retrain the denoiser architecture to estimate normalized sparse error from H-transpose y. Noise-map level comes only from training-pair RMS; this is DRUNet task adaptation, not the full DPIR plug-and-play iteration.']


class MRCCSNet(Sensed):
 def __init__(self,phi):
  super().__init__(phi);source=definitions(HERE/'vendor/mrccsnet/model/mrccsnet.py');net=source.MRCCSNet(.5)
  self.conv1=net.conv1;self.conv2=net.conv2;self.refiners=nn.ModuleList(getattr(net,'res'+str(i)) for i in range(1,9))
  self.initial=net.initial;self.relu=net.relu
 def forward(self,y):
  # Rearrange the 128 block observations as two 8-by-8 measurement planes.
  b,m,h,w=y.shape;sample=F.pixel_shuffle(y,8)
  initial=F.pixel_shuffle(self.initial(sample),2);x=self.relu(self.conv1(initial))
  for refiner in self.refiners:x=refiner(x,sample)
  return initial+self.conv2(x)
ADAPTATIONS['mrccsnet']+=['Retain the author half-rate MR-CCSNet decoder: all eight multi-resolution blocks, 64 channels, measurement-injection branches and learned initialization.','Replace learned acquisition by the common sensor; losslessly rearrange each 128-measurement vector into two 8-by-8 planes using pixel shuffle. All measurements remain available to the recovery network.']

class CASNet(Sensed):
 def __init__(self,phi):
  super().__init__(phi);util=definitions(HERE/'vendor/casnet/utils.py');source=definitions(HERE/'vendor/casnet/model_test.py',extra={'H':util.H})
  self.stages=nn.ModuleList(source.Phase(1,16) for _ in range(13));self.register_buffer('gram',phi.T@phi)
 def forward(self,y):
  b,_,h,w=y.shape;back=(rows(y)@self.phi).unsqueeze(-1);x=back
  ratio=y.new_full((b,1,16*h,16*w),.5);shape=(b,h*w,16*h,16*w)
  for i,stage in enumerate(self.stages):
   x=stage(x,ratio,self.gram,back,i%8,shape)
   if i<12:x=blocks(x).unsqueeze(-1)
  return x
ADAPTATIONS['casnet']+=['Retain author thirteen recovery phases, complete 16/32/64/128 U-shaped proximal blocks, three saliency-feature channels, learned gradient steps and deterministic reversible transformations.','Content-adaptive acquisition and its allocation detector are inapplicable under the shared fixed sensor; provide the correct uniform 0.5 sampling map. Report this as the CASNet recovery-network adaptation, not its adaptive-acquisition benchmark.']

class TFDepthToSpace(nn.Module):
 def forward(self,x):
  b,c,h,w=x.shape
  return x.reshape(b,2,2,c//4,h,w).permute(0,3,4,1,5,2).reshape(b,c//4,h*2,w*2)

class DPABottleneck(nn.Module):
 def __init__(self):
  super().__init__();self.body=nn.Sequential(nn.BatchNorm2d(256,eps=1e-5,momentum=.1),nn.SELU(),nn.Conv2d(256,64,1),nn.BatchNorm2d(64,eps=1e-5,momentum=.1),nn.SELU(),nn.Conv2d(64,64,3,padding=1),nn.BatchNorm2d(64,eps=1e-5,momentum=.1),nn.SELU(),nn.Conv2d(64,256,1))
 def forward(self,x):return x+self.body(x)
class DPADenseBlock(nn.Module):
 def __init__(self,count):
  super().__init__();self.input=nn.Sequential(nn.Conv2d(256,64,3,padding=1),nn.SELU());self.layers=nn.ModuleList()
  for i in range(count):self.layers.append(nn.Sequential(nn.BatchNorm2d(64*(i+1)),nn.SELU(),nn.Conv2d(64*(i+1),64,1),nn.BatchNorm2d(64),nn.SELU(),nn.Conv2d(64,64,3,padding=1)))
  self.out=nn.Sequential(nn.Conv2d(64*(count+1),256,1),nn.SELU())
 def forward(self,x):
  features=self.input(x)
  for layer in self.layers:features=torch.cat((features,layer(features)),1)
  return self.out(features)
class DPAAttention(nn.Module):
 def __init__(self):
  super().__init__();self.x=nn.Sequential(nn.Conv2d(256,128,3,padding=1),nn.SELU());self.y=nn.Sequential(nn.Conv2d(256,128,3,padding=1),nn.SELU())
  self.channel=nn.Sequential(nn.Linear(128,128),nn.SELU(),nn.Linear(128,128),nn.Sigmoid());self.spatial=nn.Sequential(nn.Conv2d(128,64,1),nn.SELU(),nn.Conv2d(64,1,1),nn.SELU());self.fuse=nn.Sequential(nn.Conv2d(256,256,3,padding=1),nn.SELU())
 def forward(self,x,y):
  a=self.x(x);b=self.y(y);channel=self.channel(a.mean((2,3)))[:,:,None,None]
  return x+self.fuse(torch.cat((a,b*channel*self.spatial(a)),1))
class DPANet(Sensed):
 def __init__(self,phi):
  super().__init__(phi);self.t1head=nn.Sequential(nn.Conv2d(128,256,3,padding=1),nn.SELU());self.t2head=nn.Sequential(nn.Conv2d(128,256,3,padding=1),nn.SELU())
  self.bottlenecks=nn.ModuleList(DPABottleneck() for _ in range(4));self.up1=nn.ModuleList(nn.Sequential(TFDepthToSpace(),nn.Conv2d(64,256 if i<3 else 32,3,padding=1),nn.SELU()) for i in range(4))
  self.dense5=nn.ModuleList(DPADenseBlock(5) for _ in range(4));self.dense2=nn.ModuleList(DPADenseBlock(2) for _ in range(4));self.attention=nn.ModuleList(DPAAttention() for _ in range(4))
  self.up2=nn.ModuleList(nn.Sequential(TFDepthToSpace(),nn.SELU(),nn.Conv2d(64,256 if i<3 else 32,3,padding=1),nn.SELU()) for i in range(4))
  self.t1tail=nn.Conv2d(32,1,3,padding=1);self.t2tail=nn.Sequential(nn.Conv2d(32,1,3,padding=1),nn.SELU());self.stage1=None;self.observed=None
  data=torch.load(HERE/'data/shared_data.pt',map_location='cpu',weights_only=True);self.register_buffer('unit_scale',phi.new_tensor(float(data['target'].abs().max())))
  for module in self.modules():
   if isinstance(module,(nn.Conv2d,nn.Linear)):nn.init.normal_(module.weight,std=.02);nn.init.zeros_(module.bias)
   elif isinstance(module,nn.BatchNorm2d):nn.init.normal_(module.weight,mean=1,std=.02);nn.init.zeros_(module.bias)
 def forward(self,y):
  self.observed=y;inp=y/self.unit_scale;x=self.t1head(inp);features=[]
  for bottleneck,up in zip(self.bottlenecks,self.up1):x=bottleneck(x);features.append(x);x=up(x)
  t1=self.t1tail(x).clamp(-1,1);x=self.t2head(inp)
  for dense5,dense2,attention,up,feature in zip(self.dense5,self.dense2,self.attention,self.up2,features):
   initial=x;x=x+dense5(x);x=attention(x,feature);x=x+dense2(x)+initial;x=up(x)
  self.stage1=t1*self.unit_scale;return (t1+self.t2tail(x)).clamp(-1,1)*self.unit_scale
 def training_loss(self,target):
  t1=self.stage1/self.unit_scale;pred=self.output/self.unit_scale;t=target/self.unit_scale
  tv=(t1-t1.roll(1,2)).abs().flatten(1).sum(1).mean()+(t1-t1.roll(1,3)).abs().flatten(1).sum(1).mean()
  measurement=(blocks(self.output)@self.phi.T-rows(self.observed)).abs().mean()/self.unit_scale
  return (t1-t).abs().mean()+.00018*tv+(pred-t).abs().mean()+measurement
ADAPTATIONS['dpanet']+=['PyTorch transcription of both full author TensorFlow/TensorLayer paths: four 256-channel structure bottlenecks, four detail groups with 5/2-layer dense blocks, channel/spatial cross-path attention and four pixel-shuffle upsamplers.','Input measurement grid is unchanged at 128 channels per 16-by-16 sensing block. Retain MAE on both paths, structure-path total variation weighted 0.00018 and measurement MAE. Joint end-to-end training replaces the original separate-path pretraining schedule under the shared budget.','Rescale inputs/outputs by the maximum absolute training-target value so the native hard-tanh range supports signed sparse-error amplitudes; the scale is fixed before validation/test.']

class LAPRAN(Sensed):
 def __init__(self,phi):
  super().__init__(phi);source=definitions(HERE/'vendor/lapran/lapgan_adaptiveCS_resnet.py',replacements={'self.base * ((self.fs / 2) ** 2)':'self.base * ((self.fs // 2) ** 2)'})
  self.generators=nn.ModuleList((source.LAPGAN_Generator_level1(1,128,1),source.LAPGAN_Generator_level2(1,256,1),source.LAPGAN_Generator_level3(1,512,1)))
  self.discriminators=nn.ModuleList((source.LAPGAN_Discriminator_level1(1,1),source.LAPGAN_Discriminator_level2(1,1),source.LAPGAN_Discriminator_level3(1,1)))
  data=torch.load(HERE/'data/shared_data.pt',map_location='cpu',weights_only=True);self.register_buffer('unit_scale',phi.new_tensor(float(data['target'].abs().max())));self.levels=[]
 def forward(self,y):
  if tuple(y.shape[-2:])!=(2,2):raise ValueError('LAPRAN uses the common 32-by-32 tile')
  v=y.flatten(1)/self.unit_scale;x=self.generators[0](v[:,:128]);self.levels=[x]
  x=self.generators[1](x,v[:,:256]);self.levels.append(x);x=self.generators[2](x,v);self.levels.append(x)
  return x*self.unit_scale
ADAPTATIONS['lapran']+=['Retain all author generator and discriminator levels needed for 32-by-32 outputs: 8/16/32 pixels, 64-channel generators, 2/3/3 residual blocks, learned measurement fusion, transposed-convolution refinement and adversarial losses.','Use deterministic nested subsets of the same tile measurements of lengths 128/256/512. The fourth (64-pixel) pyramid level is inapplicable to the shared 32-pixel training tiles.','Fix Python 2 integer-division dimensions for Python 3; retain the generator nonlinearities and use a training-only maximum-amplitude scale for signed sparse errors.','Train all three levels jointly with alternating discriminator/generator Adam steps, weight 0.01 adversarial BCE plus 0.99 image MSE per level; selection remains validation sparse-error MSE. This joint schedule replaces native levelwise pretraining.']

def make_model(method,phi):
 constructors={'rkccsnet':RKCCSNet,'ffdnet':FFDNet,'scsnet':SCSNet,'admmcsnet':ADMMCSNet,'drunet':DRUNet,'mrccsnet':MRCCSNet,'casnet':CASNet,'lapran':LAPRAN,'dpanet':DPANet}
 if method not in constructors:raise NotImplementedError('Adapter not completed: '+method)
 model=constructors[method](phi).to(phi.device)
 if hasattr(model,'training_loss'):
  def remember(module,inputs,output):module.output=output
  model.register_forward_hook(remember)
 return model
