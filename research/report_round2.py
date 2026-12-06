"""Build the follow-up report from recorded scores and training histories."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT/'runs/ocr/finetune_round2'
RESULT = ROOT/'results/finetune_round2'


def main():
    summary = json.loads((RESULT/'summary.json').read_text('utf8'))
    selected = summary['selected']
    names = list(summary['validation'])
    segments = ('validation','ccpd_test_recheck','external_recheck','external_unseen')
    titles = ('CCPD validation','CCPD recheck','External recheck','Unseen plate numbers')
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9})
    fig,axes = plt.subplots(2,2,figsize=(11.2,6.8),layout='constrained',sharey=True)
    for ax,key,title in zip(axes.flat,segments,titles):
        points = [100*summary[key][n]['exact']/summary[key][n]['ocr_targets'] for n in names]
        bars = ax.bar(np.arange(len(names)),points,color=['#168079' if n==selected else '#628cae'
                                                          if n=='adapter_beam' else '#bbcbd5' for n in names])
        ax.bar_label(bars,labels=[str(summary[key][n]['exact']) for n in names],padding=2,fontsize=8)
        ax.set(title=title,ylabel='Exact match (%)',ylim=(0,100),xticks=np.arange(len(names)),
               xticklabels=[n.replace('_','\n') for n in names])
        ax.grid(axis='y',alpha=.2)
    fig.savefig(RESULT/'comparison.png',dpi=175)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(9,3.7),layout='constrained')
    for name in names[2:]:
        with (RUNS/name/'history.csv').open(encoding='utf8',newline='') as stream:
            rows = list(csv.DictReader(stream))
        ax.plot([int(r['epoch']) for r in rows],
                [100*int(r['val_correct'])/int(r['val_count']) for r in rows],
                label=name,linewidth=1.65)
    ax.set(xlabel='Epoch',ylabel='Exact match on detector crops (%)')
    ax.legend(frameon=False,ncol=2,fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(RESULT/'training.png',dpi=175)
    plt.close(fig)

    def exact(m):
        return f"{m['exact']}/{m['ocr_targets']}"

    def table(names):
        rows = ['| 方案 | CCPD 验证 | CCPD 复测 | 外部复查 | 外部未见号码 |',
                '|---|---:|---:|---:|---:|']
        for name in names:
            rows.append('| '+name+' | '+' | '.join(exact(summary[s][name]) for s in segments)+' |')
        return '\n'.join(rows)

    drafts = [
        '# 车牌识别第二轮微调', '',
        f'按原验证集整牌正确数选出的方案为 `{selected}`。筛选时要求主要目标命中数和多余框数至少达到上一版的水平。新方案在正确数和字符编辑数相同时按预设实验顺序定先后。原 CCPD 留出集与外部图只用于复查。', '',
        '从 HyperLPR3 识别网络取出逐时刻的 64 维特征，保留特征提取权重。线性头从原分类器的权重开始微调，时序头在该分类器上加入卷积支路；另对原来的分数适配层继续训练。各方案使用同一检测器，更新后的识别头只用于判为蓝色的裁片。', '',
        '训练对照依次使用标注裁片、检测裁片、模拟角点偏移及模糊裁片。省份均衡实验按训练集首字出现频率为损失加权。外部数据没有参与训练或候选筛选，结果仍属于已看过数据的复查。', '',
        table(names), '',
        '![整牌准确率比较](comparison.png)', '',
        '![各模型在匹配检测裁片上的验证曲线](training.png)', '',
        '训练曲线只统计检测命中的单层验证裁片，用于选择各模型的训练轮次。上表则从验证原图开始运行完整流程，包含漏检和筛除。', '',
        '| 外部牌型 | 上一版适配层加格式解码 | 验证集选出的方案 |', '|---|---:|---:|'
    ]
    for name,group in summary['external_groups'].items():
        drafts.append(f"| {name} | {exact(group['adapter_beam'])} | {exact(group[selected])} |")
    paired = summary['paired_external'][selected]
    drafts.extend(['', f'与上一版格式解码比较，外部复查有 {paired["fixed"]} 张由错转对，{paired["regressed"]} 张由对转错。', '',
                   '逐图结果在本目录 CSV 中，权重、训练配置及逐轮数据在 `runs/ocr/finetune_round2/`。'])
    if summary['external_recheck'][selected]['exact'] < summary['external_recheck']['adapter_beam']['exact']:
        drafts.extend(['', '这轮验证集上的收益没有在两套复查中同时复现。混合牌型继续优先使用 '
                       '`adapter_beam`，新权重可通过 `--ocr tuned` 做对照。下一步优先补充训练来源和牌型覆盖，'
                       '再用一批未看过的新图验证，而不是继续用这 200 张来选参。'])
    (RESULT/'report.md').write_text('\n'.join(drafts)+'\n','utf8')


if __name__=='__main__':
    main()
