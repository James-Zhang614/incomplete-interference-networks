"""Rebuild aggregate numerical results for selected designs in Sections 6.1 and 6.2."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import sys
import argparse
import subprocess
import pandas as pd
import numpy as np
from graph import graph,components,weights,load_counts,costs,incidence
from audits import audits
from exact import full
from sensitivity import sensitivity
from deletions import study

HERE=Path(__file__).resolve().parent


def verify(peer,lo,hi,r,reference):
    labels=components(peer)
    pairs=[('vertices',len(peer),4039),('nominations',sum(peer>=0),3018),
           ('maximum received',max(load_counts(peer)),138),('blocks',len(np.unique(labels)),1045),
           ('largest block',max(np.bincount(labels)),206),('degree Q',sum(costs(peer)),81964),
           ('Law cutoff',r,7573)]
    rows=[[k,x,v,0,x==v] for k,x,v in pairs]
    rows.append(['Q lower bound',lo,81549.47,'above',lo>=81549.47])
    rows.append(['Q upper bound',hi,81549.56,'below',hi<=81549.56])
    reported={'Law':[.1875,4.998,54.803,87.039,98.831,99.905,99.999],
              'Optimal':[.3841,None,2.735,20.029,56.120,74.495,87.781]}
    for method,(length,*powers) in reported.items():
        df=reference[reference.method==method].set_index('shift')
        value=df.length.iloc[0]
        rows.append([method+' length',value,length,.00005,abs(value-length)<=.00005])
        for d,ref in zip([0.,.10,.15,.20,.225,.25],powers,strict=True):
            actual=df.at[d,'power_pct']
            rows.append([f'{method} power {d}',actual,ref if ref is not None else '<.001',
                         .0005 if ref is not None else 'below',
                         abs(actual-ref)<=.0005 if ref is not None else actual<.001])
    return pd.DataFrame(rows,columns=['statistic','computed','paper','criterion','match'])


def chart(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.hashsalt':'network','svg.fonttype':'none','font.size':10})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
    d=pd.read_csv(out/'table2_exact.csv')
    for (name,t),color in zip(d.groupby('method'),['#13766c','#4b548b']):
        ax.plot(t['shift'],t.power_pct,marker='o',ms=3,label=name,color=color)
    ax.set(title='Complete nominations',xlabel='Absolute shift',ylabel='Rejection probability (%)',ylim=(-2,103))
    ax.legend(frameon=False)
    a=pd.read_csv(out/'table2_adaptive.csv')
    for i,row in a.iterrows():
        bx.errorbar(row.power_pct,i,xerr=1.96*row.se_pp,fmt='o',capsize=3,color='#13766c')
    bx.errorbar(a.paper_pct.iloc[0],2,xerr=1.96*a.paper_se_pp.iloc[0],fmt='s',capsize=3,color='#ad5326')
    bx.set(yticks=[0,1,2],yticklabels=['Nearest block','First past 2%','Manuscript'],
           xlabel='Power (%) with 1.96 Monte Carlo SE',title='Adaptive rule at a shift of 0.15',ylim=(-.6,2.6))
    for axis in (ax,bx):
        axis.spines[['top','right']].set_visible(False)
    fig.savefig(out/'power.svg',metadata={'Date':None})
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=HERE/'data')
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--reuse-simulations',action='store_true',
                        help='Read existing adaptive and deletion results for charting only')
    args=parser.parse_args()
    out=HERE/'results'
    out.mkdir(exist_ok=True)
    subprocess.run([sys.executable,str(HERE.parent/'checks/table1.py')],check=True)
    p=graph(args.data_dir,args.offline)
    w,lo,hi=weights(incidence(p))
    ref,r=full(p,hi)
    chk=verify(p,lo,hi,r,ref)
    def save(d,name):
        d.to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
    save(chk,'verification')
    if not chk.match.all():
        raise ArithmeticError('Discrepancy in deterministic checks. See results/verification.csv')
    save(ref,'table2_exact')
    save(audits(),'table1_audit')
    if not args.reuse_simulations:
        save(study(p),'tableS10')
        save(sensitivity(p,w),'table2_adaptive')
    chart(out)
    print('Deterministic network checks:',len(chk))
    print('Monte Carlo comparisons are separate. Inspect all differences, especially adaptive power.')
    print(pd.read_csv(out/'table2_adaptive.csv').to_string(index=False))


if __name__=='__main__':
    main()
