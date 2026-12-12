"""Run the five project modules in dependency order."""
from src.risk_model import run_training
from src.attention import encode_sequence, self_attention, plot_attention
from src.config import OUTPUT_DIR
import numpy as np

if __name__=='__main__':
    print('1/5 Training ML risk classifier...'); summary=run_training(); print('Selected:',summary['selected_model'])
    print('2/5 Computing self-attention...'); sequence='ACGUACGUACGGCUA'; weights,out=self_attention(encode_sequence(sequence))
    np.savez(OUTPUT_DIR/'attention_result.npz',weights=weights,output=out,sequence=sequence); plot_attention(weights,sequence)
    print('3/5 Building RAG index...')
    from src.rag_index import build_index
    print('Indexed chunks:',build_index())
    print('4/5 Generating a sample report...')
    from src.report_generator import generate_report
    import pandas as pd
    row=pd.read_csv('data/patient_records.csv').iloc[0].to_dict()
    row={k:(None if pd.isna(v) else v) for k,v in row.items()}
    print(generate_report(row,use_llm=True)['json_path'])
    print('5/5 Creating dashboard...')
    from src.dashboard import build_dashboard
    print(build_dashboard())
