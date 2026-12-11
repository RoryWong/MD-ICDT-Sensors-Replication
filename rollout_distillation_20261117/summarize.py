"""Audited traces, one primary contrast, reproducible tables and conclusion."""
import common as c
import numpy as np
import pandas as pd
from summarize_independent import boot_delta


def main():
    c.verify();assert c.read(c.EXP/'evaluation_complete.json')['complete']
    out=c.EXP/'statistics';out.mkdir(exist_ok=True)
    rows=[]
    for path in (c.EXP/'confirmation_results/cells').rglob('*.json'):
        row=c.read(path)
        trace=c.EXP/'confirmation_results/traces'/row['method']/path.with_suffix('.csv').name
        frame=pd.read_csv(trace)
        assert len(frame)==450
        for col,key in [('v3','v3_return'),('v4','v4_return'),('expense','expense'),
                        ('switch_requested','requested_switches'),('handover_completed','completed_handovers')]:
            assert np.isclose(frame[col].sum(),row[key],rtol=0,atol=1e-8),(path,key)
        for col,key in [('qos','qos_rate'),('hard','hard_rate'),('outage','physical_outage_rate')]:
            assert np.isclose(frame[col].mean(),row[key],rtol=0,atol=1e-12)
        rows.append(row)
    df=pd.DataFrame(rows)
    assert len(df)==1000 and df.env_seed.nunique()==100 and not df.duplicated(['method','seed','env_seed']).any()
    metrics=['v4_return','v3_return','qos_rate','hard_rate','physical_outage_rate','expense',
             'requested_switches','completed_handovers','blocked_switches','max_service_failure_s']
    df.to_csv(out/'per_episode.csv',index=False,encoding='utf-8-sig')
    means=df.groupby('method')[metrics].mean();means.to_csv(out/'method_means.csv',encoding='utf-8-sig')
    df.groupby(['method','seed'])[metrics].mean().to_csv(out/'seed_means.csv',encoding='utf-8-sig')
    df.groupby(['method','stratum'])[metrics].mean().to_csv(out/'stratum_means.csv',encoding='utf-8-sig')
    envs=df.drop_duplicates('env_seed').sort_values('env_seed');strata=envs.stratum.to_numpy()
    contrasts=[]
    for metric in metrics:
        matrices=[df[df.method==arm].pivot(index='env_seed',columns='seed',values=metric).reindex(
            index=envs.env_seed,columns=c.SEEDS).to_numpy() for arm in ['RG-MD-ICDT',c.ARM]]
        for paired in [False,True]:
            samples=boot_delta(*matrices,strata,np.random.default_rng(11703001),paired,samples=20000)
            lo,hi=np.quantile(samples,[.025,.975])
            contrasts.append({'metric':metric,'difference_full_minus_simple':float(matrices[0].mean()-matrices[1].mean()),
                'lo95':float(lo),'hi95':float(hi),'primary':metric=='v4_return' and not paired,
                'seed_resampling':'paired_index_sensitivity' if paired else 'independent_primary'})
    pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False,encoding='utf-8-sig')
    primary=next(r for r in contrasts if r['primary'])
    conclusion=('完整模型获得更高主要评分' if primary['lo95']>0 else
        '简化模型获得更高主要评分' if primary['hi95']<0 else '主要评分差异未获分辨，不能判为等效')
    text=['# 简化 rollout 蒸馏实验结果','',
        '100个新环境，20层等权，每层5个环境；五模型种子。主对照为完整模型减简化GRU。',
        '这是结构、后果辅助监督、初始化和训练流程的整体简化比较，不单独归因于Transformer。','',
        '| 方法 | v4评分 | QoS/% | 断链/% | 费用 | 请求切换 | 完成切换 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,r in means.iterrows():
        text.append(f'| {arm} | {r.v4_return:.2f} | {r.qos_rate*100:.2f} | {r.physical_outage_rate*100:.2f} | {r.expense:.3f} | {r.requested_switches:.2f} | {r.completed_handovers:.2f} |')
    text.extend(['',f'主要评分差：{primary["difference_full_minus_simple"]:.2f}，95%交叉bootstrap区间 [{primary["lo95"]:.2f}, {primary["hi95"]:.2f}]。{conclusion}。',
        '', '边界：共享D2标签由原完整模型继续策略生成；简化模型未接受bootstrap后果预训练；新模型pure-v3选模，完整模型保留历史gated-v3选模；总计算量不匹配。',
        '本实验不能证明软标签、Transformer单模块或样本效率优越，不能与旧阶段A/B均值跨环境直接比较。',
        '所有次要指标与分组仅作描述；全部种子、负结果和失败均保留。'])
    (c.EXP/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    c.write(c.EXP/'statistics_complete.json',{'complete':True,'audited_steps':450000,'primary':primary,'conclusion':conclusion})
    print('\n'.join(text))


if __name__=='__main__':main()
