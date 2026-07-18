#!/usr/bin/env python
import argparse, glob, os, re, csv, math
from collections import defaultdict
import statistics as st

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--logdir', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--fig', default=None)
    args=ap.parse_args()
    rows=[]
    pat=re.compile(r'(.+)_n(.+)_seed_(\d+)\.log$')
    for f in glob.glob(os.path.join(args.logdir,'*.log')):
        m=pat.search(os.path.basename(f))
        if not m: continue
        method,n,seed=m.group(1),m.group(2),int(m.group(3))
        txt=open(f,errors='ignore').read()
        acc=re.findall(r'test Accuracy: ([0-9.]+)', txt)
        miou=re.findall(r'test Mean IoU: ([0-9.]+)', txt)
        if not acc: continue
        rows.append({'method':method,'n':n,'seed':seed,'acc':float(acc[-1])*100,'miou':float(miou[-1])*100 if miou else float('nan')})
    order={'25':25,'50':50,'100':100,'250':250,'1000':1000,'2500':2500,'10000':10000,'full':10**9}
    groups=defaultdict(list)
    for r in rows: groups[(r['method'],r['n'])].append(r)
    summary=[]
    for (method,n),rs in sorted(groups.items(), key=lambda kv:(kv[0][0],order.get(kv[0][1],999999999))):
        acc=[r['acc'] for r in rs]; miou=[r['miou'] for r in rs if not math.isnan(r['miou'])]
        summary.append({
            'method':method,'n':n,'seeds':' '.join(map(str,sorted(r['seed'] for r in rs))), 'count':len(rs),
            'acc_mean':sum(acc)/len(acc), 'acc_std':st.stdev(acc) if len(acc)>1 else 0.0,
            'miou_mean':sum(miou)/len(miou) if miou else '', 'miou_std':st.stdev(miou) if len(miou)>1 else (0.0 if miou else '')
        })
    out=args.out or os.path.join(args.logdir,'data_efficiency_summary.csv')
    with open(out,'w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=['method','n','seeds','count','acc_mean','acc_std','miou_mean','miou_std'])
        w.writeheader(); w.writerows(summary)
    print('wrote',out)
    for r in summary:
        print(f"{r['method']:10s} n={r['n']:>5s} count={r['count']} acc={r['acc_mean']:.2f}?{r['acc_std']:.2f} miou={r['miou_mean'] if r['miou_mean']=='' else format(r['miou_mean'],'.2f')}")
    fig=args.fig or os.path.join(args.logdir,'data_efficiency_mfcadpp.pdf')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        methods=['uvnet','aagnet','uvnet_aug','aagnet_aug','fovnet','ours']
        labels={'uvnet':'UV-Net','aagnet':'AAGNet','uvnet_aug':'UV-Net (aug)','aagnet_aug':'AAGNet (aug)','fovnet':'FoV-Net','ours':'RI-BRT'}
        plt.figure(figsize=(7.2,4.6))
        for method in methods:
            xs=[]; ys=[]; es=[]
            for n in ['25','50','100','250','1000','2500','10000','full']:
                match=[r for r in summary if r['method']==method and r['n']==n]
                if not match: continue
                xs.append(order[n] if n!='full' else 20000)
                ys.append(match[0]['acc_mean']); es.append(match[0]['acc_std'])
            if xs:
                plt.plot(xs,ys,marker='o',linewidth=2,label=labels.get(method,method))
                plt.fill_between(xs,[y-e for y,e in zip(ys,es)],[y+e for y,e in zip(ys,es)],alpha=0.15)
        plt.xscale('log')
        plt.xticks([25,50,100,250,1000,2500,10000,20000],['25','50','100','250','1000','2500','10000','full'],rotation=0)
        plt.xlabel('Training Samples')
        plt.ylabel('Accuracy (%)')
        plt.ylim(0,100)
        plt.grid(True,which='both',ls='--',alpha=0.3)
        plt.legend(ncol=2,fontsize=9)
        plt.tight_layout()
        plt.savefig(fig,bbox_inches='tight')
        print('wrote',fig)
    except Exception as e:
        print('plot failed:',e)
if __name__=='__main__': main()

