import numpy as np
import pytest
from src.attention import encode_sequence, self_attention
from src.rag_index import chunk_text
from src.schemas import ClinicalSafetyReport
from src.config import DISCLAIMER


def test_attention_shape_and_rows():
    seq='ACGUACGUACGGCUA'
    weights,out=self_attention(encode_sequence(seq))
    assert weights.shape==(len(seq),len(seq))
    assert out.shape[0]==len(seq)
    assert np.allclose(weights.sum(axis=1),1.0)


def test_attention_rejects_invalid_sequence():
    with pytest.raises(ValueError): encode_sequence('ACGXAC')
    with pytest.raises(ValueError): encode_sequence('ACG')


def test_chunk_overlap():
    text=' '.join(f'token{i}' for i in range(700))
    chunks=chunk_text(text,350,50)
    assert len(chunks)==2
    assert chunks[0].split()[-50:]==chunks[1].split()[:50]
    assert all(300<=len(c.split())<=500 for c in chunks)


def test_report_schema():
    report=ClinicalSafetyReport(Eligible_For_Vaccine=False,Recommended_Dose_mg=0.0,
      Reasoning_Steps=['Insufficient information'],FDA_Safety_Warnings_Cited=['Source excerpt'],Disclaimer=DISCLAIMER)
    assert report.Recommended_Dose_mg==0.0
    with pytest.raises(Exception):
        ClinicalSafetyReport(Eligible_For_Vaccine='maybe',Recommended_Dose_mg=0.0,
          Reasoning_Steps=[],FDA_Safety_Warnings_Cited=[],Disclaimer=DISCLAIMER)
