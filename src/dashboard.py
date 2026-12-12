"""Module 5: exactly three panels, built from saved module outputs."""
import json
import numpy as np
import matplotlib.pyplot as plt
from src.config import OUTPUT_DIR, FIGURES_DIR


def build_dashboard(save_path=FIGURES_DIR/'dashboard.png'):
    metrics_path=OUTPUT_DIR/'risk_metrics.json'; roc_path=OUTPUT_DIR/'roc_data.npz'; att_path=OUTPUT_DIR/'attention_result.npz'
    if not metrics_path.exists() or not roc_path.exists(): raise FileNotFoundError('Run python -m src.risk_model first.')
    if not att_path.exists(): raise FileNotFoundError('Run python -m src.attention first.')
    metrics=json.loads(metrics_path.read_text()); roc=np.load(roc_path); att=np.load(att_path)
    fig,axes=plt.subplots(1,3,figsize=(16,4.8))
    axes[0].plot(roc['fpr'],roc['tpr'],label=f"AUC = {float(roc['auc']):.3f}"); axes[0].plot([0,1],[0,1],'--',label='Chance')
    axes[0].set(title=f"ML ROC — {metrics['selected_model'].replace('_',' ').title()}",xlabel='False Positive Rate',ylabel='True Positive Rate'); axes[0].legend()
    seq=str(att['sequence']); im=axes[1].imshow(att['weights'],cmap='viridis',aspect='auto')
    axes[1].set(title='mRNA Self-Attention',xlabel='Attending TO position',ylabel='Attending FROM position')
    axes[1].set_xticks(range(len(seq)),list(seq)); axes[1].set_yticks(range(len(seq)),list(seq)); fig.colorbar(im,ax=axes[1],fraction=.046)
    latencies=[]
    log=OUTPUT_DIR/'retrieval_log.jsonl'
    if log.exists():
        for line in log.read_text().splitlines():
            try: latencies.append(float(json.loads(line)['latency_seconds']))
            except Exception: pass
    report_lat=[]
    for p in (OUTPUT_DIR/'reports').glob('*.json'):
        try: report_lat.append(float(json.loads(p.read_text()).get('_metadata',{}).get('llm_latency_seconds',0)))
        except Exception: pass
    rag=float(np.mean(latencies)) if latencies else 0.0
    llm=float(np.mean([x for x in report_lat if x>0])) if any(x>0 for x in report_lat) else 0.0
    axes[2].bar(['RAG retrieval','LLM generation'],[rag,llm]); axes[2].set(title='Average Pipeline Latency',ylabel='Seconds'); axes[2].tick_params(axis='x',rotation=15)
    fig.suptitle('mRNA-VIP — Clinical Safety & Dosage Intelligence (Educational Demo)',fontsize=13)
    fig.tight_layout(); fig.savefig(save_path,dpi=180,bbox_inches='tight'); plt.close(fig)
    return str(save_path)

if __name__=='__main__': print(build_dashboard())
