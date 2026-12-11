"""Resumable sequential execution with command and failure records."""
import argparse
import subprocess
import sys
import time
import common as c


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');a=p.parse_args()
    c.verify(); assert c.read(c.EXP/'acceptance.json')['passed']
    assert c.read(c.EXP/'batch_acceptance.json')['passed']
    jobs=[]
    for seed in c.SEEDS:
        for script in ['train_distillation.py']:
            jobs.append((f'{script[:-3]}_s{seed}',[script,'--seed',str(seed),'--device',a.device]))
    for label,argv in jobs:
        log=c.EXP/'logs'/f'{label}.log';log.parent.mkdir(exist_ok=True)
        command=[sys.executable,'-B',str(c.EXP/argv[0]),*argv[1:]]
        c.write(c.EXP/'progress.json',{'phase':label,'status':'running'})
        start=time.perf_counter()
        with log.open('a',encoding='utf-8') as handle:
            result=subprocess.run(command,cwd=c.ROOT,stdout=handle,stderr=subprocess.STDOUT)
        record={'label':label,'command':command,'exit_code':result.returncode,'elapsed_s':time.perf_counter()-start}
        with (c.EXP/'commands.jsonl').open('a',encoding='utf-8') as handle:
            handle.write(__import__('json').dumps(record,ensure_ascii=False)+'\n')
        print(record,flush=True)
        if result.returncode:
            c.write(c.EXP/'progress.json',{'phase':label,'status':'failed','log':str(log)})
            raise RuntimeError(f'{label} failed; see {log}')
    # Process-isolated seeds share no RNG, checkpoint or validation-cell files.
    # Five independent CUDA contexts fit within the measured 12 GB GPU memory.
    for script in ['select_checkpoint.py','evaluate.py']:
        running=[]
        for seed in c.SEEDS:
            label=f'{script[:-3]}_s{seed}'
            log=c.EXP/'logs'/f'{label}.log'
            handle=log.open('a',encoding='utf-8')
            argv=[sys.executable,'-B',str(c.EXP/script),'--seed',str(seed),'--device',a.device]
            process=subprocess.Popen(argv,cwd=c.ROOT,stdout=handle,stderr=subprocess.STDOUT)
            running.append((label,process,handle,time.perf_counter(),argv))
        failures=[]
        for label,process,handle,start,argv in running:
            code=process.wait();handle.close()
            record={'label':label,'command':argv,'exit_code':code,'elapsed_until_join_s':time.perf_counter()-start,'parallel_seeds':5}
            with (c.EXP/'commands.jsonl').open('a',encoding='utf-8') as handle:
                handle.write(__import__('json').dumps(record,ensure_ascii=False)+'\n')
            print(record,flush=True)
            if code:failures.append(label)
        if failures:raise RuntimeError(f'Seed jobs failed: {failures}')
    total=sum(c.read(c.EXP/f'evaluation_complete_s{s}.json')['cells'] for s in c.SEEDS)
    assert total==1000
    c.write(c.EXP/'evaluation_complete.json',{'complete':True,'cells':total,'parallel_seeds':5})
    for script in ['summarize.py','benchmark.py']:
        log=c.EXP/'logs'/f'{script[:-3]}.log'
        argv=[sys.executable,'-B',str(c.EXP/script)]
        if script=='benchmark.py':argv+=['--device',a.device]
        with log.open('a',encoding='utf-8') as handle:
            result=subprocess.run(argv,cwd=c.ROOT,stdout=handle,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{script} failed; see {log}')
    c.verify()
    c.write(c.EXP/'pipeline_complete.json',{'complete':True,'results':'RESULTS.md','all_five_seeds_retained':True})
    c.write(c.EXP/'progress.json',{'phase':'complete','status':'complete'})


if __name__=='__main__':main()
