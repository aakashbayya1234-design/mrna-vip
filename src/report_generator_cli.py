import pandas as pd
from src.config import DATA_DIR
from src.report_generator import generate_report
if __name__=='__main__':
    df=pd.read_csv(DATA_DIR/'patient_records.csv')
    row=df.iloc[0].to_dict()
    row={k:(None if pd.isna(v) else v) for k,v in row.items()}
    result=generate_report(row,use_llm=True)
    print('JSON:',result['json_path'])
    print('Markdown:',result['markdown_path'])
