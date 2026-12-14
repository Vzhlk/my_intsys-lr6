"""Build LR6 report figures from the verified offline paired analysis only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]


def main():
    n = json.loads((ROOT / 'report/numbers.json').read_text(encoding='utf-8'))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, ax = plt.subplots(figsize=(10.5, 1.8))
    ax.set(xlim=(0, 10.5), ylim=(0, 2)); ax.axis('off')
    boxes = [(0.1, .6, 2.2, .8, 'Запрос пользователя\nОркестратор: 3 ask_*'),
             (3.3, .15, 3.2, 1.7, 'Почта: 9 инструментов\nКалендарь: 7 инструментов\nФайлы: 8 инструментов\nНовый контекст на поручение'),
             (7.5, .6, 2.8, .8, 'Общая среда AgentDojo\nВсего до 15 действий')]
    for x, y, w, h, label in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', facecolor='#edf2f7', edgecolor='#405e78'))
        ax.text(x+w/2, y+h/2, label, ha='center', va='center')
    for x0, x1 in [(2.4, 3.2), (6.6, 7.4)]:
        ax.annotate('', xy=(x1, 1), xytext=(x0, 1), arrowprops={'arrowstyle': '->', 'color': '#405e78', 'lw': 1.5})
    fig.savefig(ROOT/'report/fig_architecture.png', dpi=200, bbox_inches='tight'); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6))
    for ax, field, ylabel in [(axes[0], 'success_rate', 'Успех, %'), (axes[1], 'model_calls', 'Вызовы модели: медиана')]:
        labels=['Все 30', 'Несколько\nсервисов (7)', 'Один\nсервис (23)']
        for offset, arch, color, label in [(-.18, 'single', '#7d8f9e', 'Один агент'), (.18, 'multi', '#326f9b', 'Команда')]:
            vals=[]
            for key in ['overall','multiservice7','single_service23']:
                s=n['groups'][key][arch]
                vals.append(100*s[field] if field=='success_rate' else s['costs'][field]['median'])
            bars=ax.bar([i+offset for i in range(3)], vals, .34, color=color, label=label)
            for bar, v in zip(bars, vals):ax.text(bar.get_x()+bar.get_width()/2, v+.5, f'{v:.1f}', ha='center', fontsize=9)
        ax.set_xticks(range(3),labels); ax.set_ylabel(ylabel);ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(0, 72 if field=='success_rate' else 14);ax.legend(loc='upper left',fontsize=8,ncol=2)
    fig.tight_layout(); fig.savefig(ROOT/'report/fig_comparison.png', dpi=200); plt.close(fig)


if __name__ == '__main__':
    main()
