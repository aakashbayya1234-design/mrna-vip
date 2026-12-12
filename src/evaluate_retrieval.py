"""Run five representative guideline retrieval checks and write a Markdown audit table."""
from src.rag_index import query_guidelines
from src.config import OUTPUT_DIR

QUESTIONS = [
    'What temperature ranges are used for long-term storage and how long can a thawed vial stay refrigerated?',
    'What is the age-banded reference approach for children aged 5 to 11 years?',
    'Which patient conditions require secondary clinician review?',
    'How soon must a moderate or severe adverse event be documented?',
    'What should happen if a cold-chain temperature deviation lasts longer than one hour?',
]

if __name__ == '__main__':
    rows=[]
    for question in QUESTIONS:
        result=query_guidelines(question,k=3)
        top=result['results'][0]['text'].replace('|','\\|').replace('\n',' ')
        rows.append((question,top,result['latency_seconds']))
    md='# RAG Retrieval Smoke Test\n\n| Question | Top retrieved chunk | Latency (s) |\n|---|---|---:|\n'
    for q,chunk,latency in rows:
        md+=f'| {q} | {chunk} | {latency:.4f} |\n'
    (OUTPUT_DIR/'retrieval_test_results.md').write_text(md,encoding='utf-8')
    print(md)
