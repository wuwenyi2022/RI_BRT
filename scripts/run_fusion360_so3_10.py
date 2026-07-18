#!/usr/bin/env python3
import json, os, re, subprocess, time
from pathlib import Path

ROOT = Path('/root/RI-BRT/code/so3_fusion360_10')
ROOT.mkdir(parents=True, exist_ok=True)
manifest = json.load(open('/root/RI-BRT/code/so3_fusion360_10_manifest.json'))
base_env = os.environ.copy()
base_env.update({'PYTHONUNBUFFERED':'1', 'PYTHONWARNINGS':'ignore::FutureWarning', 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'})
models = {
 'FoV-Net': {
  'cwd':'/root/RI-BRT/code',
  'cmd':['/root/autodl-tmp/conda_envs/ribrt/bin/python','-u','main.py','--mode','test','--dataset','fusion360','--data_root','/root/autodl-tmp/formal_data','--graph_path','ri_graphs','--batch_size','64','--num_workers','12','--ckpt','/root/RI-BRT/code/checkpoints/0629/0925/best.ckpt','--backbone','gat'],
  'patterns':(r'^test Accuracy:\s*([0-9.]+)',r'^test Mean IoU:\s*([0-9.]+)')},
 'RI-BRT': {
  'cwd':'/root/RI-BRT/code',
  'cmd':['/root/autodl-tmp/conda_envs/ribrt/bin/python','-u','main.py','--mode','test','--dataset','fusion360','--data_root','/root/autodl-tmp/formal_data','--graph_path','ri_graphs','--batch_size','64','--num_workers','12','--ckpt','/root/RI-BRT/code/checkpoints/0629/0947/best.ckpt','--backbone','fov_brepformer','--tf_layers','4','--tf_heads','4','--tf_hidden','128','--relation_bias_init','local','--graph_pool','max_avg','--joint_bias','--relation_cache','--max_batch_tokens','1200000'],
  'patterns':(r'^test Accuracy:\s*([0-9.]+)',r'^test Mean IoU:\s*([0-9.]+)')},
 'BRepFormer': {
  'cwd':'/root/BRepFormer',
  'cmd':['/root/brepformer_venv/bin/python','-u','train.py','test','--dataset_path','/root/autodl-tmp/brepformer_data/fusion360','--num_classes','8','--batch_size','32','--num_workers','12','--checkpoint','/root/BRepFormer/results/paper_fusion360_seed0/0717/011339/best-v1.ckpt','--gpus','1','--precision','16','--seed','0'],
  'patterns':(r'Overall Per-Face Accuracy:\s*([0-9.]+)',r'Mean IoU:\s*([0-9.]+)')},
 'BRT': {
  'cwd':'/root/BRT-main',
  'cmd':['/root/autodl-tmp/conda_envs/ribrt/bin/python','-u','segmentation.py','test','--num_classes','8','--dataset_dir','/root/autodl-tmp/brt_data/fusion360','--batch_size','16','--num_workers','0','--checkpoint','/root/BRT-main/results/brt_fusion360_b16_seed0/0708/095157/best.ckpt','--gpu','0','--seed','0','--experiment_name','so3_fusion360_eval'],
  'patterns':(r'test_acc\s+[^0-9]*([0-9]+\.[0-9]+)',r'test_iou\s+[^0-9]*([0-9]+\.[0-9]+)'),
  'extra_env':{'BRT_ROTATE_TENSOR':'1'}},
}
summary_path=ROOT/'results.json'
results={}
if summary_path.exists():
    try: results=json.load(open(summary_path))
    except Exception: pass
for model,spec in models.items():
    results.setdefault(model,[])
    done={int(x['rotation']) for x in results[model] if x.get('status')=='ok'}
    for item in manifest['rotations']:
        i=int(item['id'])
        if i in done: continue
        env=base_env.copy(); env['SO3_ROTATION_MATRIX']=json.dumps(item['matrix'],separators=(',',':'))
        env.update(spec.get('extra_env',{}))
        log=ROOT/f"{model.lower().replace('-','').replace(' ','_')}_rot_{i:02d}.log"
        print(f"[START] {time.ctime()} {model} rotation={i}",flush=True)
        with open(log,'w') as f:
            proc=subprocess.run(spec['cmd'],cwd=spec['cwd'],env=env,stdout=f,stderr=subprocess.STDOUT,text=True)
        txt=log.read_text(errors='replace')
        ma=re.search(spec['patterns'][0],txt,re.M); mi=re.search(spec['patterns'][1],txt,re.M)
        row={'rotation':i,'returncode':proc.returncode,'status':'ok' if proc.returncode==0 and ma and mi else 'failed'}
        if ma and mi: row.update({'acc':float(ma.group(1)),'miou':float(mi.group(1))})
        results[model]=[x for x in results[model] if int(x['rotation'])!=i]+[row]
        summary_path.write_text(json.dumps(results,indent=2)+'\n')
        print(f"[DONE] {time.ctime()} {model} rotation={i} {row}",flush=True)
        if row['status']!='ok':
            print(f"[FAIL] inspect {log}",flush=True)
            raise SystemExit(2)
print('[ALL_DONE]',time.ctime(),flush=True)
