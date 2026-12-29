"""Per-model report figures; plotting never runs inference or a world renderer."""
from .io import save_json
from . import report_evaluation as report

LABELS = ['Верстак', 'Дерев. кирка', 'Камень', 'Кам. кирка', 'Железо']


def checkpoint_inventory(session):
    rows = []
    for folder in sorted((session.training_dir/'checkpoints').iterdir()):
        metadata = report._read(folder/'training_run.json')
        if not metadata:
            continue
        weights = [p for p in folder.iterdir() if p.name in ('model.pt','model.safetensors')]
        rows.append(dict(checkpoint=folder.name, epoch=metadata.get('metrics',{}).get('epoch'),
            optimizer_steps=metadata.get('metrics',{}).get('optimizer_steps'),
            weights_sha256=report.sha256(weights[0]) if len(weights)==1 else None,
            can_evaluate=folder.name in ('best','final')))
    return rows


def learning_points(session):
    """Only this training run, same held-out scope and decoding; deduplicate weights."""
    current = report._read(session.run_dir/'manifest.json')['report_protocol']
    ignored = {'checkpoint','checkpoint_files'}
    shared = {k:v for k,v in current.items() if k not in ignored}
    points, seen = [], set()
    for path in sorted(session.run_dir.parent.glob('*/summary.json')):
        summary = report._read(path)
        manifest = report._read(path.parent/'manifest.json',{})
        protocol = manifest.get('report_protocol',{})
        if not summary.get('complete') or {k:v for k,v in protocol.items() if k not in ignored} != shared:
            continue
        weights = tuple(sorted((k.rsplit('/',1)[-1],v) for k,v in protocol.get('checkpoint_files',{}).items()
                               if k.endswith(('/model.pt','/model.safetensors'))))
        if weights in seen:
            continue
        seen.add(weights)
        passport = summary['passport']
        for row in summary['tasks']:
            points.append(dict(task=row['task'], checkpoint=passport['checkpoint'],
                source_bytes=passport['training_source_bytes'], tokens=passport['training_tokens'],
                epoch=(passport.get('checkpoint_metrics') or {}).get('epoch'), success_rate=row['success_rate']))
    return points


def plot(session):
    import matplotlib.pyplot as plt
    import numpy as np

    data = report.export(session)
    rows = data['tasks']
    folder = session.run_dir/'figures'
    folder.mkdir(exist_ok=True)
    saved = []
    def save(fig, name):
        fig.tight_layout()
        for ext in ('png','pdf'):
            fig.savefig(folder/(name+'.'+ext), dpi=170, bbox_inches='tight')
        saved.append(str(folder/(name+'.png')))
        plt.show()
        plt.close(fig)

    x = np.arange(len(rows))
    fig,ax = plt.subplots(figsize=(9,4))
    values = [100*r['observed_success_rate'] if r['observed_success_rate'] is not None else float('nan') for r in rows]
    bars = ax.bar(x,values,color=['#2f7d78' if r['complete'] else '#aebdc6' for r in rows])
    for b,r in zip(bars,rows):
        ax.text(b.get_x()+b.get_width()/2,(b.get_height() if r['episodes'] else 0)+2,
                f"{r['successes']}/{r['episodes']}"+(' *' if not r['complete'] else ''),ha='center')
    ax.set(xticks=x,xticklabels=LABELS,ylim=(0,110),ylabel='SR, %',
           title='Выполнение инструкций (* неполная оценка)')
    save(fig,'01_success_rate')

    for unit,label in [('bytes','Байты'),('content_tokens','BPE-токены' if session.training_manifest.get('model_family','gpt2')=='gpt2' else 'Байтовые позиции')]:
        fig,axes = plt.subplots(1,2,figsize=(12,4))
        for ax,part,title in zip(axes,('prompt','response'),('Вход','Ответ')):
            values = [r.get('mean_'+part+'_'+unit+'_per_episode') for r in rows]
            ax.bar(x,[v if v is not None else float('nan') for v in values],color='#427ba1')
            ax.set(xticks=x,xticklabels=LABELS,ylabel=label+' / эпизод',title=title)
            ax.tick_params(axis='x',labelrotation=20)
        save(fig,'02_volume_'+unit)

    for unit,label in [('bytes','Байты reasoning / решение'),('tokens','Собственные единицы reasoning / решение')]:
        fig,ax = plt.subplots(figsize=(12,4))
        for i,task in enumerate(report.TASKS):
            for success,shift,color in [(True,-.17,'#2f7d78'),(False,.17,'#b97053')]:
                values = [e['mean_reasoning_'+unit+'_per_decision'] for e in data['episodes']
                          if e['task']==task and e['success']==success
                          and e['mean_reasoning_'+unit+'_per_decision'] is not None]
                if values:
                    boxes=ax.boxplot([values],positions=[i+shift],widths=.25,patch_artist=True,
                                     manage_ticks=False,showfliers=False)
                    boxes['boxes'][0].set_facecolor(color)
                    ax.scatter(np.full(len(values),i+shift),values,s=12,c=color,alpha=.5)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color='#2f7d78',label='Успех'),Patch(color='#b97053',label='Неудача')])
        ax.set(xticks=x,xticklabels=LABELS,ylabel=label,
               title='Распределение средних длин по эпизодам; отсутствующая группа не равна нулю')
        save(fig,'03_reasoning_'+unit)

    dynamic=session.training_manifest.get('model_family','gpt2')!='gpt2'
    unit='chunk' if dynamic else 'token'
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,part,title in zip(axes,('prompt','response'),('Вход','Ответ')):
        values=[r.get(part+'_bytes_per_'+unit) for r in rows]
        ax.bar(x,[v if v is not None else float('nan') for v in values],color='#706399')
        ax.set(xticks=x,xticklabels=LABELS,ylabel='Байты / '+('выбранный чанк' if dynamic else 'BPE-токен'),title=title)
        ax.tick_params(axis='x',labelrotation=20)
    save(fig,'04_segmentation_efficiency')

    fig,ax=plt.subplots(figsize=(10,4));bottom=np.zeros(len(rows))
    for reason in sorted({r['stop_reason'] for r in data['stop_reasons']}):
        values=np.array([sum(r['episodes'] for r in data['stop_reasons'] if r['task']==task and r['stop_reason']==reason) for task in report.TASKS])
        ax.bar(x,values,bottom=bottom,label=reason);bottom+=values
    ax.set(xticks=x,xticklabels=LABELS,ylabel='Эпизоды',title='Причины завершения')
    if data['stop_reasons']:ax.legend()
    save(fig,'05_stop_reasons')

    points=learning_points(session)
    save_json(session.run_dir/'learning_points.json',points)
    for unit,label in [('source_bytes','Обработанные при обучении исходные байты'),('tokens','Обработанные при обучении позиции модели')]:
        available=[p for p in points if p[unit] is not None]
        if len({p[unit] for p in available})<2:
            print('SR от объёма обучения ('+unit+'): недостаточно оценённых контрольных точек; кривая не строится.')
            continue
        fig,ax=plt.subplots(figsize=(9,4))
        for task,name in zip(report.TASKS,LABELS):
            group=sorted([p for p in available if p['task']==task],key=lambda p:p[unit])
            ax.plot([p[unit] for p in group],[100*p['success_rate'] for p in group],marker='o',label=name)
        ax.set(xlabel=label,ylabel='SR, %',ylim=(0,105));ax.legend()
        save(fig,'06_learning_'+unit)
    save_json(session.run_dir/'figure_index.json',saved)
    return saved
