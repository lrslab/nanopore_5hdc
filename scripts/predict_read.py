"""Predict per-C calls using one fixed checkpoint and one fixed threshold."""
from pathlib import Path
import argparse,json,csv
import numpy as np,pysam,pod5,torch
from torch.nn import functional as F
from features import extract,auxiliary
ROOT=Path(__file__).resolve().parents[1]
a=argparse.ArgumentParser();a.add_argument('--bam',required=True);a.add_argument('--pod5',required=True);a.add_argument('--read-id',required=True);a.add_argument('--positions',help='comma-separated zero-based query C positions; omit for all eligible called Cs');a.add_argument('--output',required=True);a.add_argument('--device',default='cpu');args=a.parse_args()
meta=json.loads((ROOT/'calibration.json').read_text())
record=None
with pysam.AlignmentFile(args.bam,check_sq=False) as bam:
 for r in bam:
  if r.query_name==args.read_id and not r.is_secondary and not r.is_supplementary:
   assert record is None;record=r
assert record is not None,'read UUID absent from the move-bearing BAM'
seq=record.get_forward_sequence();assert seq is not None
if args.positions:cp=np.array([int(v) for v in args.positions.split(',')],np.int64)
else:
 cp=np.flatnonzero(np.frombuffer(seq.encode(),dtype='S1')==b'C');cp=cp[(cp>=4)&(cp<len(seq)-4)];cp=np.array([q for q in cp if set(seq[q-4:q+5])<=set('ACGT')],np.int64)
assert len(cp)>0 and len(np.unique(cp))==len(cp);assert ((cp>=4)&(cp<len(seq)-4)).all();assert all(seq[q]=='C' and set(seq[q-4:q+5])<=set('ACGT') for q in cp)
info={t:record.get_tag(t) for t in ['mv','ts','ns','sm','sd']}
with pod5.Reader(args.pod5) as reader:
 raw=next(reader.reads(selection=[args.read_id]));si,ki,focus,scale=extract(seq,raw,info,cp);aa=auxiliary(seq,info,cp)
model=torch.jit.load(str(ROOT/'model.pt'),map_location=args.device).eval();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;out=[]
with torch.inference_mode():
 for j in range(0,len(cp),512):
  x=torch.as_tensor(si[j:j+512],device=args.device).unsqueeze(1);q=torch.as_tensor(ki[j:j+512].astype(np.int64),device=args.device);q=F.one_hot(q,num_classes=5)[...,:4].permute(0,1,3,2).reshape(-1,36,64).float();aux=torch.as_tensor(aa[j:j+512],device=args.device);f=torch.as_tensor(focus[j:j+512],device=args.device);out.append(model(x,q,aux,f).softmax(1)[:,1].cpu().numpy())
p=np.concatenate(out);refmap={}
if not record.is_unmapped:
 for q,rp in record.get_aligned_pairs(matches_only=True):refmap[len(seq)-1-q if record.is_reverse else q]=rp
rows=[dict(read_id=args.read_id,query_C_pos0=int(q),reference_name=record.reference_name or '',reference_pos0=refmap.get(int(q),''),strand='-' if record.is_reverse else '+',probability=float(pp),called_modified=int(pp>=meta['threshold']),threshold=meta['threshold'],Q_annotation=float(record.get_tag('qs')) if record.has_tag('qs') else '',model='model.pt') for q,pp in zip(cp,p)]
with open(args.output,'w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');w.writeheader();w.writerows(rows)
print(json.dumps(dict(read_id=args.read_id,C=len(cp),called_modified=int((p>=meta['threshold']).sum()),model='model.pt',threshold=meta['threshold'],scope='basecalled query C; unaligned or mismatched C were not the primary validation cohort',no_Q_filter=True)))
