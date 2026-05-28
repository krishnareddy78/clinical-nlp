# Clinical NLP — Dental Note Entity Extraction (LLM)

[![LangChain](https://img.shields.io/badge/LangChain-0.2-green)](https://python.langchain.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991)](https://openai.com/)

Integrates **OpenAI API + LangChain** to extract structured clinical entities and patient sentiment from unstructured dental notes, improving insurance claim coding accuracy by surfacing ADA CDT procedure codes and ICD-10 diagnoses automatically.

---

## What It Does

```
Free-text Dental Note
  "Pt presents with #14 MOD caries, completed composite restoration.
   Patient anxious but tolerated well. Prescribed Ibuprofen 600mg prn."
        │
        ▼
  GPT-4o + LangChain Extraction
        │
        ▼
  StructuredClinicalNote {
    procedures: [{description: "composite restoration #14 MOD", ada_code: "D2391"}],
    diagnoses:  [{description: "caries", icd_code: "K02.9"}],
    medications: [{name: "Ibuprofen", dosage: "600mg", route: "oral"}],
    patient_sentiment: "negative",
    sentiment_reasoning: "Patient described as anxious",
    follow_up_required: false
  }
        │
        ▼
  ClaimCodingSuggester → billing review queue
```

## Key Features

- **ADA CDT code extraction** — maps procedure descriptions to billing codes
- **ICD-10 diagnosis coding** — standardizes diagnoses for claim submission
- **Tooth-level localization** — FDI/Universal numbering from note text
- **Patient sentiment analysis** — flags negative experiences for follow-up
- **Batch processing** — handles large note backlogs with token tracking
- **Fallback parsing** — recovers partial JSON from malformed LLM responses

## Usage

```python
from src.pipeline import ClinicalNLPPipeline, ClaimCodingSuggester

pipeline = ClinicalNLPPipeline(model="gpt-4o", temperature=0)
note = "Patient presents with severe pain tooth #30. Diagnosed irreversible pulpitis. RCT initiated."

result = pipeline.extract(note)
print(result.procedures)        # [{description: "RCT", ada_code: "D3330", ...}]
print(result.patient_sentiment) # "negative"

suggester = ClaimCodingSuggester()
codes = suggester.suggest_codes(result)
```

## Project Structure

```
clinical-nlp/
├── src/
│   ├── pipeline.py           # Core LangChain extraction pipeline
│   ├── batch_processor.py    # Async batch + retry logic
│   └── evaluation.py         # Precision/recall vs ground truth codes
├── tests/
│   └── test_pipeline.py
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...

python -c "
from src.pipeline import ClinicalNLPPipeline
p = ClinicalNLPPipeline()
r = p.extract('Pt has cavity on #8, composite placed.')
print(r.model_dump_json(indent=2))
"
```

## Tech Stack

LangChain, OpenAI GPT-4o, Pydantic v2, Python 3.11
