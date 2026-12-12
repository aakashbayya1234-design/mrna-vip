"""Module 4: grounded, validated report generation. Never outputs clinical advice."""
import json, time, re
from datetime import datetime
from src.schemas import ClinicalSafetyReport
from src.config import REPORTS_DIR, DISCLAIMER
from src.rag_index import query_guidelines
from src.risk_model import predict_patient

SYSTEM_RULES = '''You create an educational engineering summary, NOT medical advice.
Use ONLY the supplied Module 1 risk prediction and retrieved guideline excerpts as factual grounding.
Never invent a clinical metric, statistic, contraindication, or guideline.
Never recommend a dose. Set Recommended_Dose_mg to 0.0 to mean no dose recommendation.
Set Eligible_For_Vaccine to false because this dataset and retrieved snippets do not establish full clinical eligibility.
If evidence is insufficient, state that explicitly. Cite only exact short excerpts supplied below.
Return only JSON matching the requested schema. Always include the disclaimer.'''


def _safety_guard(report, retrieved_text):
    # Project-specific conservative rule from the supplied guide: >100 mcg is a high-reactogenicity
    # candidate requiring clinician review. It is not a universal dosing rule.
    joined=' '.join(retrieved_text).lower()
    if 'doses above 100 micrograms' in joined or 'exceeding 100 micrograms' in joined:
        # We deliberately never allow a generated dose recommendation in this learning platform.
        report.Recommended_Dose_mg=0.0
        report.Eligible_For_Vaccine=False
    report.Disclaimer=DISCLAIMER
    report.Eligible_For_Vaccine=False
    report.Recommended_Dose_mg=0.0
    return report


def _fallback_report(risk, chunks):
    citations=[]
    for chunk in chunks:
        # Select short source-backed sentences, not invented paraphrases.
        for sentence in re.split(r'(?<=[.!?])\s+',chunk):
            if any(term in sentence.lower() for term in ['secondary clinician review','absolute contraindications','should have dosing deferred','must never be refrozen','documented within 24 hours','monitored for at least']):
                citations.append(sentence.strip())
                if len(citations)==3: break
        if len(citations)==3: break
    return ClinicalSafetyReport(
        Eligible_For_Vaccine=False,
        Recommended_Dose_mg=0.0,
        Reasoning_Steps=[f"The educational classifier labelled this record {risk['risk_label']} risk (predicted high-risk probability {risk['risk_probability']:.3f}).",
                         'The supplied dataset does not include enough information to determine clinical eligibility or assess all contraindications.',
                         'No dose is recommended. A qualified clinician must assess the patient using current official product information.'],
        FDA_Safety_Warnings_Cited=citations or ['No sufficiently specific warning excerpt was retrieved for this query.'],
        Disclaimer=DISCLAIMER)


def generate_report(patient: dict, use_llm=True):
    risk=predict_patient(patient)
    q=(f"mRNA safety guidance for age {patient.get('Age')} years, candidate dose "
       f"{patient.get('Vaccine_Dose_mcg')} micrograms, biomarker level {patient.get('Biomarker_Level')} mg/L, "
       f"{patient.get('Pre_Existing_Conditions')} pre-existing conditions and prior reaction history "
       f"{patient.get('Prior_Reaction_History')}. Include dosing bands, precautions and contraindications.")
    retrieval=query_guidelines(q,k=3)
    chunks=[x['text'] for x in retrieval['results']]
    llm_latency=0.0; report=None; provider='deterministic_fallback'
    if use_llm:
        try:
            from dotenv import load_dotenv
            import os
            from openai import OpenAI
            load_dotenv(); key=os.getenv('OPENAI_API_KEY')
            if key:
                client=OpenAI(api_key=key); provider='openai'
                prompt={'risk_prediction':risk,'retrieved_guideline_chunks':chunks,
                        'required_fields':list(ClinicalSafetyReport.model_fields.keys()),
                        'important':'The dose field must be 0.0 and eligibility false. No medical advice.'}
                for attempt in range(2):
                    started=time.perf_counter()
                    response=client.chat.completions.create(model=os.getenv('OPENAI_MODEL','gpt-4o-mini'),
                        temperature=0, response_format={'type':'json_object'},
                        messages=[{'role':'system','content':SYSTEM_RULES},
                                  {'role':'user','content':json.dumps(prompt)}])
                    llm_latency+=time.perf_counter()-started
                    try:
                        report=ClinicalSafetyReport.model_validate_json(response.choices[0].message.content)
                        break
                    except Exception:
                        if attempt==1: raise ValueError('LLM response failed schema validation after exactly one retry.')
        except ImportError:
            provider='deterministic_fallback'
        except Exception as exc:
            # If API is configured but fails, do not silently misrepresent an LLM result.
            if provider=='openai': raise RuntimeError(f'LLM report generation failed: {exc}') from exc
    if report is None: report=_fallback_report(risk,chunks)
    report=_safety_guard(report,chunks)
    report_data=report.model_dump()
    report_data['_metadata']={'provider':provider,'retrieval_latency_seconds':retrieval['latency_seconds'],
                              'llm_latency_seconds':llm_latency,'generated_at':datetime.now().isoformat(timespec='seconds'),
                              'risk_prediction':risk,'source':'student-provided synthetic case-study data and reference guide'}
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    json_path=REPORTS_DIR/f'clinical_safety_report_{stamp}.json'
    md_path=REPORTS_DIR/f'clinical_safety_report_{stamp}.md'
    json_path.write_text(json.dumps(report_data,indent=2),encoding='utf-8')
    md='''# Educational Clinical Safety Summary\n\n> **NOT CLINICAL GUIDANCE.** This is a student engineering demonstration and must not be used for patient care or dosing decisions.\n\n'''
    md+=f"**Educational eligibility flag:** {report.Eligible_For_Vaccine}\n\n**Dose field (mg):** {report.Recommended_Dose_mg} *(0.0 = no dose recommendation)*\n\n## Reasoning\n"
    md+=''.join(f'- {x}\n' for x in report.Reasoning_Steps)
    md+='\n## Retrieved source excerpts\n'+''.join(f'- “{x}”\n' for x in report.FDA_Safety_Warnings_Cited)
    md+='\n## Disclaimer\n'+report.Disclaimer+'\n'
    md_path.write_text(md,encoding='utf-8')
    return {'report':report_data,'retrieval':retrieval,'json_path':str(json_path),'markdown_path':str(md_path)}

if __name__ == '__main__':
    from src.config import DATA_DIR
    import pandas as pd
    df = pd.read_csv(DATA_DIR/'patient_records.csv')
    row = df.iloc[0].to_dict()
    row = {k: (None if pd.isna(v) else v) for k,v in row.items()}
    result = generate_report(row, use_llm=True)
    print('JSON:', result['json_path'])
    print('Markdown:', result['markdown_path'])
