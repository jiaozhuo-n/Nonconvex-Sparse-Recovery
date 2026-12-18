"""Alternating full-pyramid LAPRAN GAN training under the shared budget."""
import copy,math,time
import torch
from torch.nn import functional as F
from restoration_models import make_model

def train_trial(method,trial_index,lr,opts,sensor,data,args,folder,driver):
 done=folder/f'trial_{trial_index}_done.json'
 if done.exists():return driver.run.read(done)
 driver.run.study.core.set_seed(opts.seed)
 target,y,vt,vy=data;micro=min(args.microbatch or 2,opts.batch)
 model=make_model(method,sensor['phi']);G=list(model.generators.parameters());D=list(model.discriminators.parameters())
 optG=torch.optim.Adam(G,lr=torch.tensor(lr,device='cuda'),capturable=True,foreach=False)
 optD=torch.optim.Adam(D,lr=torch.tensor(lr,device='cuda'),capturable=True,foreach=False)
 schedG=torch.optim.lr_scheduler.ReduceLROnPlateau(optG,factor=.5,patience=12,min_lr=lr/128)
 schedD=torch.optim.lr_scheduler.ReduceLROnPlateau(optD,factor=.5,patience=12,min_lr=lr/128)
 checkpoint=folder/f'trial_{trial_index}_best.pt';latest=folder/f'trial_{trial_index}_resume.pt'
 initial=driver.validate(model,vt,vy,2);best=initial;best_epoch=0;start_epoch=1;history=[];elapsed=0.
 if not checkpoint.exists():torch.save(dict(state=driver.cpu_state(model),validation_mse=best,epoch=0),checkpoint)
 if latest.exists():
  state=torch.load(latest,map_location='cuda',weights_only=False);model.load_state_dict(state['state'])
  for name,obj in (('optG',optG),('optD',optD),('schedG',schedG),('schedD',schedD)):obj.load_state_dict(state[name])
  best=state['best'];best_epoch=state['best_epoch'];start_epoch=state['epoch']+1;history=state['history'];elapsed=state['seconds'];del state
 static_x=target[:opts.batch].clone();static_y=y[:opts.batch].clone()
 def step():
  model.train();optD.zero_grad(set_to_none=False)
  for offset in range(0,opts.batch,micro):
   with torch.no_grad():model(static_y[offset:offset+micro]);fakes=list(model.levels)
   for disc,fake in zip(model.discriminators,fakes):
    factor=static_x.shape[-1]//fake.shape[-1];truth=(static_x[offset:offset+micro]/model.unit_scale)[...,::factor,::factor]
    real=disc(truth);generated=disc(fake)
    value=(F.binary_cross_entropy(real,torch.ones_like(real))+F.binary_cross_entropy(generated,torch.zeros_like(generated)))/(opts.batch/micro)
    value.backward()
  torch.nn.utils.clip_grad_norm_(D,1.);optD.step();optG.zero_grad(set_to_none=False)
  for parameter in D:parameter.requires_grad_(False)
  total=target.new_zeros(())
  for offset in range(0,opts.batch,micro):
   model(static_y[offset:offset+micro]);objective=target.new_zeros(())
   for disc,fake in zip(model.discriminators,model.levels):
    factor=static_x.shape[-1]//fake.shape[-1];truth=(static_x[offset:offset+micro]/model.unit_scale)[...,::factor,::factor];score=disc(fake)
    objective=objective+.99*(fake-truth).square().mean()+.01*F.binary_cross_entropy(score,torch.ones_like(score))
   objective=objective/(opts.batch/micro);objective.backward();total=total+objective.detach()
  torch.nn.utils.clip_grad_norm_(G,1.);optG.step()
  for parameter in D:parameter.requires_grad_(True)
  return total
 graph=None;validator=None;started=time.perf_counter()
 if not args.no_graphs:
  original=driver.cpu_state(model);states=[copy.deepcopy(o.state_dict()) for o in (optG,optD)];stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   for _ in range(3):step()
  torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
  def restore():
   model.load_state_dict(original)
   for optimizer,saved in zip((optG,optD),states):
    if saved['state']:
     for key,state in saved['state'].items():
      param=optimizer.param_groups[0]['params'][key]
      for name,value in state.items():
       current=optimizer.state[param][name]
       if torch.is_tensor(current):current.copy_(value)
    else:
     for state in optimizer.state.values():
      for value in state.values():
       if torch.is_tensor(value):value.zero_()
  restore();graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):static_loss=step()
  restore();del original,states;validator=driver.CapturedValidation(model,vt,vy,2)
 for epoch in range(start_epoch,args.epochs+1):
  model.train();order=torch.randperm(len(target),generator=torch.Generator(device='cuda').manual_seed(opts.seed+31000+epoch),device='cuda');total=0.
  for start in range(0,len(target),opts.batch):
   indices=order[start:start+opts.batch];static_x.copy_(target[indices]);static_y.copy_(y[indices])
   if graph is not None:graph.replay();value=static_loss
   else:value=step()
   total+=float(value)*opts.batch
  error=validator() if validator is not None else driver.validate(model,vt,vy,2)
  if not math.isfinite(error):raise FloatingPointError('Nonfinite LAPRAN validation loss')
  schedG.step(error);schedD.step(error)
  if error<best:
   best=error;best_epoch=epoch;torch.save(dict(state=driver.cpu_state(model),validation_mse=best,epoch=epoch),checkpoint)
  history.append(dict(epoch=epoch,train_objective=total/len(target),validation_mse=error,best_mse=best,lr=float(optG.param_groups[0]['lr'])))
  driver.run.csvsave(folder/f'trial_{trial_index}_history.csv',history);seconds=elapsed+time.perf_counter()-started
  if epoch==1 or epoch%5==0:
   print('TRAIN',method,'trial',trial_index,'epoch',epoch,'val',error,'best',best,'seconds',round(seconds,1),flush=True)
   torch.save(dict(state=driver.cpu_state(model),optG=optG.state_dict(),optD=optD.state_dict(),schedG=schedG.state_dict(),schedD=schedD.state_dict(),best=best,best_epoch=best_epoch,epoch=epoch,history=history,seconds=seconds),latest)
  if epoch>=args.min_epochs and epoch-best_epoch>=args.patience:break
 result=dict(method=method,trial=trial_index,lr=lr,validation_mse=best,initial_validation_mse=initial,best_epoch=best_epoch,epochs_completed=epoch,effective_batch=opts.batch,microbatch=micro,seconds=elapsed+time.perf_counter()-started,checkpoint=str(checkpoint),checkpoint_sha256=driver.run.sha(checkpoint),parameter_count=sum(p.numel() for p in G+D),training_loss='Sum over three pyramid levels: 0.99 unit-range MSE + 0.01 generator BCE; alternating discriminator BCE with separate Adam',generator_parameters=sum(p.numel() for p in G),discriminator_parameters=sum(p.numel() for p in D))
 driver.save(done,result);print('TRIAL_DONE',result,flush=True);return result
