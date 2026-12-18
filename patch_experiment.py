"""Shared CUDA training, validation and tiled inference for the 17 patch-based baselines."""
from __future__ import annotations
import copy
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

import sparse_corruption as experiment
from observations import conditions, observation
import unfolded_models
import restoration_models
import multiscale_models

HERE = Path(__file__).resolve().parent
run = experiment.run
SOURCE = HERE / "data"
MULTISCALE = ("cppnet", "hunet")
MODEL_MODULES = {
    **dict.fromkeys(('istanetplus','ampnet','qista','tista','alista','hyperlista'), unfolded_models),
    **dict.fromkeys(('rkccsnet','ffdnet','scsnet','admmcsnet','mrccsnet','casnet','lapran','dpanet','drunet'), restoration_models),
    **dict.fromkeys(MULTISCALE, multiscale_models),
}
METHODS = tuple(MODEL_MODULES)
LABELS = {name: module.LABELS[name] for name, module in MODEL_MODULES.items()}
# Microbatches used by the archived trials; effective batch remains eight.
MICRO = {
    **dict.fromkeys(METHODS, 2),
    **dict.fromkeys(("istanetplus", "ampnet", "qista", "tista", "alista",
                     "rkccsnet", "ffdnet", "scsnet", "admmcsnet", "casnet"), 8),
    "hunet": 4,
}

def make_model(method, sensor):
    return MODEL_MODULES[method].make_model(method, sensor)

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8');temporary.replace(path)

def prepare():
    protocol=run.read(SOURCE/'protocol.json');opts=SimpleNamespace(**protocol['settings'])
    sensor=torch.load(SOURCE/'sensor.pt',map_location='cpu',weights_only=True)
    manifest=protocol['photo_manifest']
    for split in manifest.values():
        for photo in split:
            if run.sha(HERE / photo['path'])!=photo['sha256']:raise ValueError('Development image changed: '+photo['id'])
    train=run.crops(manifest['train_selected'],opts.n_train,opts.crop,99101)
    valid=run.crops(manifest['validation_selected'],opts.n_val,opts.crop,99102)
    z,e=experiment.corrupt(train,opts,opts.seed+81000)
    vz,ve=experiment.corrupt(valid,opts,opts.seed+82000)
    scale=float(e.square().mean().sqrt())
    if abs(scale-float(sensor['scale']))>1e-7:raise ValueError('Training normalization differs')
    H=sensor['phi']
    if not torch.allclose(H@H.T,torch.eye(len(H)),atol=2e-5):raise ValueError('H must have orthonormal rows')
    sensor={k:v.cuda() if torch.is_tensor(v) else v for k,v in sensor.items()}
    return opts,sensor,(e.cuda()/scale,experiment.measure(z,sensor),ve.cuda()/scale,experiment.measure(vz,sensor))

def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

@torch.no_grad()
def validate(model,target,observed,batch):
    model.eval();total=0.
    for i in range(0,len(target),batch):total+=float((model(observed[i:i+batch])-target[i:i+batch]).square().sum())
    return total/target.numel()

def loss_for(model,pred,target):
    return model.training_loss(target) if hasattr(model,'training_loss') else (pred-target).square().mean()

class CapturedValidation:
    def __init__(self,model,target,y,batch):
        self.model=model;self.target=target;self.y=y;self.batch=batch
        model.eval()
        with torch.no_grad():
            for _ in range(3):model(y[:batch])
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                total=target.new_zeros((),dtype=torch.float64)
                for start in range(0,len(y),batch):
                    output=model(y[start:start+batch])
                    total=total+(output-target[start:start+batch]).square().sum().double()
                self.output=total/target.numel()
    @torch.no_grad()
    def __call__(self):
        self.model.eval();self.graph.replay();return float(self.output)

class TileValidation:
    def __init__(self,model,target,y,batch):
        self.model=model;self.target=target;self.y=y;self.batch=batch
        self.input=y[:batch].clone();model.eval()
        with torch.no_grad():
            for _ in range(3):model(self.input)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self.output=model(self.input)
    @torch.no_grad()
    def __call__(self):
        self.model.eval();total=0.
        for start in range(0,len(self.y),self.batch):
            self.input.copy_(self.y[start:start+self.batch]);self.graph.replay()
            total+=float((self.output-self.target[start:start+self.batch]).square().sum())
        return total/self.target.numel()


def train_trial(method,trial_index,lr,opts,sensor,data,args,folder):
    checkpoint=folder/f'trial_{trial_index}_best.pt';latest=folder/f'trial_{trial_index}_resume.pt'
    done=folder/f'trial_{trial_index}_done.json'
    if done.exists():return run.read(done)
    target,y,vt,vy=data;micro=min(args.microbatch or MICRO[method],opts.batch)
    if opts.batch%micro:raise ValueError('Microbatch must divide eight')
    run.core.set_seed(opts.seed)
    model=make_model(method,sensor['phi']);params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(params,lr=torch.tensor(lr,device='cuda'),capturable=True,foreach=False,fused=method == 'hunet')
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=12,min_lr=lr/128)
    initial=validate(model,vt,vy,micro);best=initial;best_epoch=0;history=[];start_epoch=1;elapsed=0.
    torch.save(dict(state=cpu_state(model),validation_mse=best,epoch=0),checkpoint) if not checkpoint.exists() else None
    if latest.exists():
        state=torch.load(latest,map_location='cuda',weights_only=False)
        model.load_state_dict(state['state']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        start_epoch=state['epoch']+1;best=state['best'];best_epoch=state['best_epoch'];history=state['history'];elapsed=state['seconds']
        del state
    started=time.perf_counter();model.train();graph=None;validator=None
    static_x=target[:opts.batch].clone();static_y=y[:opts.batch].clone()
    if not args.no_graphs:
        # Capture the complete effective batch, including accumulation and Adam.
        original=cpu_state(model);rng=torch.cuda.get_rng_state();old_optimizer=copy.deepcopy(optimizer.state_dict())
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=False)
                for offset in range(0,opts.batch,micro):
                    pred=model(static_y[offset:offset+micro]);value=loss_for(model,pred,static_x[offset:offset+micro])/(opts.batch/micro);value.backward()
                torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step()
                del pred,value
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        model.load_state_dict(original);torch.cuda.set_rng_state(rng)
        if old_optimizer['state']:optimizer.load_state_dict(old_optimizer)
        else:
            for state in optimizer.state.values():
                for item in state.values():
                    if torch.is_tensor(item):item.zero_()
        optimizer.zero_grad(set_to_none=False)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            optimizer.zero_grad(set_to_none=False);static_loss=target.new_zeros(())
            for offset in range(0,opts.batch,micro):
                pred_static=model(static_y[offset:offset+micro])
                loss_static=loss_for(model,pred_static,static_x[offset:offset+micro])/(opts.batch/micro)
                static_loss=static_loss+loss_static.detach();loss_static.backward()
            torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step()
        # Recording executes one update; discard it while keeping captured buffers.
        model.load_state_dict(original)
        if old_optimizer['state']:
            for key,state in old_optimizer['state'].items():
                parameter=optimizer.param_groups[0]['params'][key]
                for name,item in state.items():
                    current=optimizer.state[parameter][name]
                    if torch.is_tensor(current):current.copy_(item)
        else:
            for state in optimizer.state.values():
                for item in state.values():
                    if torch.is_tensor(item):item.zero_()
        del original,old_optimizer
        validator = TileValidation(model, vt, vy, 8) if method in MULTISCALE else CapturedValidation(model, vt, vy, 2)
    for epoch in range(start_epoch,args.epochs+1):
        model.train();gen=torch.Generator(device='cuda').manual_seed(opts.seed+31000+epoch)
        order=torch.randperm(len(target),generator=gen,device='cuda');total=0.
        for begin in range(0,len(target),opts.batch):
            if graph is not None:
                indices=order[begin:begin+opts.batch]
                static_x.copy_(target[indices]);static_y.copy_(y[indices]);graph.replay()
                total+=float(static_loss)*opts.batch
                continue
            optimizer.zero_grad(set_to_none=False)
            for sub in range(begin,begin+opts.batch,micro):
                indices=order[sub:sub+micro]
                if graph is None:
                    pred=model(y[indices]);value=loss_for(model,pred,target[indices])/(opts.batch/micro);value.backward()
                else:
                    static_x.copy_(target[indices]);static_y.copy_(y[indices]);graph.replay();value=static_loss
                total+=float(value.detach())*opts.batch
            torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step()
        error=validator() if validator is not None else validate(model,vt,vy,micro)
        if not math.isfinite(error):raise FloatingPointError(f'{method}: nonfinite validation loss at epoch {epoch}')
        scheduler.step(error)
        if error<best:
            best=error;best_epoch=epoch
            torch.save(dict(state=cpu_state(model),validation_mse=best,epoch=epoch),checkpoint)
        history.append(dict(epoch=epoch,train_objective=total/len(target),validation_mse=error,best_mse=best,lr=float(optimizer.param_groups[0]['lr'])))
        run.csvsave(folder/f'trial_{trial_index}_history.csv',history)
        seconds=elapsed+time.perf_counter()-started
        if epoch==1 or epoch%5==0:
            print('TRAIN',method,'trial',trial_index,'epoch',epoch,'val',f'{error:.7g}','best',f'{best:.7g}', 'seconds',round(seconds,1),flush=True)
            torch.save(dict(state=cpu_state(model),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,
                            best=best,best_epoch=best_epoch,history=history,seconds=seconds),latest)
        if epoch>=args.min_epochs and epoch-best_epoch>=args.patience:break
    result=dict(method=method,trial=trial_index,lr=lr,validation_mse=best,initial_validation_mse=initial,best_epoch=best_epoch,epochs_completed=epoch,
                effective_batch=opts.batch,microbatch=micro,seconds=elapsed+time.perf_counter()-started,checkpoint=str(checkpoint),
                checkpoint_sha256=run.sha(checkpoint),parameter_count=sum(p.numel() for p in params),
                training_loss={'istanetplus':'Sparse-error MSE plus transform symmetry','qista':'Sparse-error MSE plus transform symmetry','scsnet':'Sum of seven initial-output MSEs and seven refined-output MSEs','dpanet':'Unit-range structure MAE + 0.00018 periodic structure TV + final MAE + measurement MAE'}.get(method,'Normalized sparse-error MSE'))
    save(done,result);print('TRIAL_DONE',json.dumps(result),flush=True);del model,graph,optimizer;torch.cuda.empty_cache()
    return result

@torch.no_grad()
def evaluate(method,selection,opts,sensor,args,folder):
    final=folder/'test_metrics.csv'
    if final.exists():return
    record=torch.load(selection['checkpoint'],map_location='cpu',weights_only=True)
    model=make_model(method,sensor['phi']);model.load_state_dict(record['state']);model.eval();del record
    photos=run.read(SOURCE/'test_manifest.json')['images'];rows=[]
    for photo in photos:
        if run.sha(HERE / photo['path']) != photo['sha256']:
            raise ValueError('Test photograph changed: '+photo['id'])
    batch=args.eval_batch or (32 if method in MULTISCALE else 8)
    static_y=torch.zeros(batch,len(sensor['phi']),2,2,device='cuda')
    # One inference graph is reused for every tile and photograph.
    graph=None
    if not args.no_graphs:
        for _ in range(3):model(static_y)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):static_out=model(static_y)
    for photo in photos:
        truth=run.gray(photo['path']);h,w=truth.shape
        padded=np.pad(truth,((0,(-h)%32),(0,(-w)%32)),mode='reflect')
        x=torch.from_numpy(padded.copy())[None,None]
        seed=opts.seed+int(hashlib.sha256(photo['id'].encode()).hexdigest()[:7],16)
        for condition in conditions():
            z, _ = observation(x, opts, seed, condition["probability"], condition["amplitude"])
            if condition['probability']==.02 and condition['amplitude']==.5:
                old=HERE/'assets/reconstructions'/photo['id']/'noisy_raw.npy'
                if old.exists() and not np.allclose(z.squeeze().numpy()[:h,:w],np.load(old),atol=1e-7,rtol=0):
                    raise ValueError('Observation mismatch with old comparison: '+photo['id'])
            y=experiment.measure(z,sensor)
            tiles=F.unfold(y,2,stride=2).transpose(1,2).reshape(-1,len(sensor['phi']),2,2)
            predictions=[]
            for i in range(0,len(tiles),batch):
                own=tiles[i:i+batch];count=len(own)
                if graph is None:pred=model(own)
                else:
                    static_y.zero_();static_y[:count].copy_(own);graph.replay();pred=static_out[:count]
                predictions.append(pred.detach().cpu())
            predicted=torch.cat(predictions).flatten(1).T.unsqueeze(0)
            estimated=F.fold(predicted,padded.shape,kernel_size=32,stride=32).squeeze().numpy()*float(sensor['scale'])
            restored=(z.squeeze().numpy()-estimated)[:h,:w]
            if not np.isfinite(restored).all():raise FloatingPointError('Nonfinite restored image')
            metrics=run.images.image_metrics(restored,truth)
            clipped=np.clip(restored,0,1);delta=clipped-truth
            metrics.update(mae=float(np.abs(delta).mean()),lepr_percent=float((np.abs(delta)>.05).mean()*100))
            rows.append(dict(image=photo['id'],seed=opts.seed,method=method,**condition,**metrics))
            if condition['probability']==.02 and condition['amplitude']==.5:
                dest=args.output/'reconstructions'/photo['id'];dest.mkdir(parents=True,exist_ok=True)
                np.save(dest/f'{method}_raw.npy',restored)
                Image.fromarray(np.rint(clipped*255).astype(np.uint8)).save(dest/f'{method}.png')
        run.csvsave(folder/'test_metrics_partial.csv',rows);print('PHOTO_DONE',method,photo['id'],flush=True)
    if len(rows)!=24*6:raise ValueError('Incomplete Kodak24 test set')
    run.csvsave(final,rows)
    own=[r for r in rows if r['family']=='probability' and r['probability']==.02]
    summary=dict(method=method,n_images=len(own),seed=opts.seed)
    for key in ('psnr','ssim','mse','mae','lepr_percent'):
        v=np.array([r[key] for r in own]);summary[key+'_mean']=float(v.mean());summary[key+'_image_sd']=float(v.std(ddof=1))
    save(folder/'test_summary.json',summary);print('EVALUATED',json.dumps(summary),flush=True)

def process_alive(pid):
    if os.name=='nt':
        import ctypes
        kernel=ctypes.windll.kernel32
        kernel.OpenProcess.argtypes=(ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong)
        kernel.OpenProcess.restype=ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes=(ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong))
        kernel.CloseHandle.argtypes=(ctypes.c_void_p,)
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:return False
        code=ctypes.c_ulong()
        try:return bool(kernel.GetExitCodeProcess(handle,ctypes.byref(code))) and code.value==259
        finally:kernel.CloseHandle(handle)
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False

@torch.no_grad()
def tune_hyperlista(opts,sensor,data,args,folder):
    final=folder/'grid_selection.json'
    if final.exists():return run.read(final)
    from unfolded_models import rows
    model=make_model('hyperlista',sensor['phi']);model.eval();net=model.network
    _,_,target,y=data;truth=F.unfold(target,16,stride=16).transpose(1,2).reshape(-1,256);b=rows(y)
    coefficients=[(float(beta),float(theta),float(ss)) for beta in np.linspace(.001,.01,11) for theta in np.linspace(.001,.01,11) for ss in np.linspace(.1,1,21)]
    candidates=8;n=len(b);repeated=b.repeat(candidates,1);repeated_truth=truth.repeat(candidates,1)
    for name in ('c_beta','c_theta','c_ss'):
        parameter=getattr(net,name);parameter.requires_grad_(False);parameter.data=parameter.detach().repeat(candidates*n,1)
    for _ in range(3):net(repeated)
    graph=None
    if not args.no_graphs:
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            predictions=net(repeated);losses=(predictions-repeated_truth).square().reshape(candidates,n,256).mean((1,2))
    records=[];started=time.perf_counter()
    for start in range(0,len(coefficients),candidates):
        own=coefficients[start:start+candidates];padded=own+[own[-1]]*(candidates-len(own));values=b.new_tensor(padded)
        for j,name in enumerate(('c_beta','c_theta','c_ss')):getattr(net,name).copy_(values[:,j].repeat_interleave(n).unsqueeze(1))
        if graph is not None:graph.replay();errors=losses.detach().cpu().tolist()
        else:errors=(net(repeated)-repeated_truth).square().reshape(candidates,n,256).mean((1,2)).cpu().tolist()
        for cfg,error in zip(own,errors):records.append(dict(c_beta=cfg[0],c_theta=cfg[1],c_ss=cfg[2],validation_mse=float(error),finite=math.isfinite(error)))
        if start%128==0:
            finite=[r['validation_mse'] for r in records if r['finite']]
            print('GRID',min(start+candidates,len(coefficients)),'/',len(coefficients),'best',min(finite) if finite else 'none',flush=True)
            save(folder/'grid_progress.json',dict(evaluated=len(records),total=len(coefficients),best=min(finite) if finite else None))
    valid=[r for r in records if r['finite']]
    if not valid:raise RuntimeError('No finite HyperLISTA grid candidate')
    best=min(valid,key=lambda r:r['validation_mse']);run.csvsave(folder/'validation_grid.csv',records)
    if graph is not None:del graph,predictions,losses
    for name in ('c_beta','c_theta','c_ss'):getattr(net,name).data=b.new_tensor([[best[name]]])
    path=folder/'validation_grid_best.pt';torch.save(dict(state=cpu_state(model),validation_mse=best['validation_mse'],epoch=0),path)
    result=dict(method='hyperlista',trial='validation_grid',validation_mse=best['validation_mse'],checkpoint=str(path),checkpoint_sha256=run.sha(path),coefficients={k:best[k] for k in ('c_beta','c_theta','c_ss')},fixed_step=net.gamma[0],grid_candidates=len(records),finite_candidates=len(valid),seconds=time.perf_counter()-started,parameter_count=3,gradient_training=False,selection='Minimum normalized sparse-error MSE on all 64 validation crops; no test data used')
    save(final,result);save(folder/'trial_grid_done.json',result);print('GRID_DONE',json.dumps(result),flush=True)
    del model;torch.cuda.empty_cache();return result


def worker(args):
    method=args.worker;folder=args.output/method;folder.mkdir(parents=True,exist_ok=True)
    def complete():return (folder/'test_summary.json').is_file() and (folder/'test_metrics.csv').is_file()
    if complete():
        print('ALREADY_COMPLETED',method,flush=True);return
    marker=folder/'active_parallel_worker.json'
    if marker.exists():
        pid=int(run.read(marker)['pid'])
        if pid!=os.getpid() and process_alive(pid):
            print('WAIT_FOR_EXISTING_WORKER',method,pid,flush=True)
            while process_alive(pid) and not complete():time.sleep(5)
            if complete():
                print('ALREADY_COMPLETED',method,flush=True);return
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    if not (SOURCE / 'shared_data.pt').exists():
        build_training_tensors()
    opts,sensor,data=prepare()
    save(folder/'method_protocol.json',dict(method=method,settings=dict(epochs=args.epochs,min_epochs=args.min_epochs,patience=args.patience,trials=args.trials,seed=opts.seed),
         source=run.read(HERE/'vendor'/method/'source_manifest.json'),adaptations=MODEL_MODULES[method].ADAPTATIONS[method],
         original_protocol_sha256=run.sha(SOURCE/'protocol.json'),sensor_sha256=run.sha(SOURCE/'sensor.pt'),
         adapter_sha256=run.sha(Path(MODEL_MODULES[method].__file__)),runner_sha256=run.sha(Path(__file__)),
         selection='Validation crop MSE only; no test result used in selection'))
    (folder/'adapter_snapshot.py').write_bytes((Path(MODEL_MODULES[method].__file__)).read_bytes())
    records=[]
    if method == 'hyperlista':
        chosen = tune_hyperlista(opts, sensor, data, args, folder)
        save(folder/'selection.json', chosen)
        evaluate(method, chosen, opts, sensor, args, folder)
        return
    rates=(.004,.04) if method=='tista' else (1e-4,1e-3)
    for index,lr in enumerate(rates[:args.trials]):
        try:
            if method=='lapran':
                from lapran_training import train_trial as adversarial_trial
                records.append(adversarial_trial(method,index,lr,opts,sensor,data,args,folder,sys.modules[__name__]))
            else:records.append(train_trial(method,index,lr,opts,sensor,data,args,folder))
        except FloatingPointError as exc:
            failed=dict(method=method,trial=index,lr=lr,status='nonfinite_training',error=str(exc),traceback=traceback.format_exc())
            save(folder/f'trial_{index}_failed.json',failed);print('TRIAL_FAILED',json.dumps(failed),flush=True)
            if method == "casnet":
                best_file = folder / f"trial_{index}_best.pt"
                if best_file.exists():
                    best = torch.load(best_file, map_location="cpu", weights_only=True)
                    validation = float(best["validation_mse"])
                    if int(best["epoch"]) > 0 and math.isfinite(validation):
                        records.append(dict(method=method, trial=index, lr=lr,
                                            validation_mse=validation, best_epoch=best["epoch"],
                                            checkpoint=str(best_file), checkpoint_sha256=run.sha(best_file),
                                            training_status="aborted_nonfinite_with_valid_best_checkpoint"))
    if not records:raise RuntimeError('No valid training trial for '+method)
    chosen=min(records,key=lambda r:r['validation_mse']);save(folder/'selection.json',chosen)
    evaluate(method,chosen,opts,sensor,args,folder)


def build_training_tensors():
 protocol=run.read(SOURCE/'protocol.json');opts=SimpleNamespace(**protocol['settings'])
 sensor=torch.load(SOURCE/'sensor.pt',map_location='cpu',weights_only=True)
 for photos in protocol['photo_manifest'].values():
  for photo in photos:
   if run.sha(HERE / photo['path'])!=photo['sha256']:raise ValueError('Image changed: '+photo['id'])
 tx=run.crops(protocol['photo_manifest']['train_selected'],opts.n_train,opts.crop,99101)
 vx=run.crops(protocol['photo_manifest']['validation_selected'],opts.n_val,opts.crop,99102)
 z,e=experiment.corrupt(tx,opts,opts.seed+81000);vz,ve=experiment.corrupt(vx,opts,opts.seed+82000)
 scale=float(e.square().mean().sqrt())
 if abs(scale-float(sensor['scale']))>1e-7:raise ValueError('Normalization changed')
 data=dict(target=e/scale,observed=experiment.measure(z,sensor),validation_target=ve/scale,validation_observed=experiment.measure(vz,sensor),sensor=sensor)
 dest=SOURCE/'shared_data.pt';torch.save(data,dest)
 print(f"Saved {dest}", flush=True)


def evaluate_saved(methods, args):
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    if not (SOURCE / "shared_data.pt").exists():
        build_training_tensors()
    settings = SimpleNamespace(**run.read(SOURCE / "protocol.json")["settings"])
    sensor = {
        key: value.cuda() if torch.is_tensor(value) else value
        for key, value in torch.load(SOURCE / "sensor.pt", map_location="cpu", weights_only=True).items()
    }
    selections = run.read(HERE / "checkpoints/patch_selections.json")
    for method in methods:
        selection = selections[method]
        checkpoint = HERE / "assets/checkpoints" / method / selection["checkpoint"]
        if run.sha(checkpoint) != selection["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum failed: {method}")
        selection["checkpoint"] = str(checkpoint)
        folder = args.output / method
        folder.mkdir(parents=True, exist_ok=True)
        evaluate(method, selection, settings, sensor, args, folder)
        torch.cuda.empty_cache()
