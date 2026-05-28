"""
Clinical NLP pipeline for extracting structured entities and sentiment
from unstructured dental notes using OpenAI API + LangChain.
Improves claim coding accuracy by surfacing procedure codes, diagnoses,
and patient-reported sentiment from free-text documentation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from langchain.callbacks import get_openai_callback
from langchain.chains import LLMChain
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output schemas
# ---------------------------------------------------------------------------

class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    MIXED = "mixed"


class ToothLocation(BaseModel):
    tooth_number: str | None = None        # FDI or Universal numbering
    quadrant: str | None = None
    surface: str | None = None             # M, D, B, L, O


class ClinicalProcedure(BaseModel):
    description: str
    ada_code: str | None = Field(None, description="ADA CDT procedure code e.g. D0220")
    tooth_location: ToothLocation | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class Diagnosis(BaseModel):
    icd_code: str | None = Field(None, description="ICD-10 code e.g. K02.9")
    description: str
    severity: str | None = None           # mild / moderate / severe
    tooth_location: ToothLocation | None = None


class Medication(BaseModel):
    name: str
    dosage: str | None = None
    route: str | None = None
    indication: str | None = None


class StructuredClinicalNote(BaseModel):
    """Fully parsed clinical note ready for claim coding."""
    chief_complaint: str | None = None
    procedures: list[ClinicalProcedure] = Field(default_factory=list)
    diagnoses: list[Diagnosis] = Field(default_factory=list)
    medications: list[Medication] = Field(default_factory=list)
    patient_sentiment: SentimentLabel = SentimentLabel.NEUTRAL
    sentiment_reasoning: str | None = None
    anesthesia_used: bool = False
    follow_up_required: bool = False
    missing_information: list[str] = Field(default_factory=list)
    raw_note_excerpt: str | None = None


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a clinical NLP specialist for a dental practice management platform.
Your task is to extract structured clinical entities from dental notes to assist with
accurate insurance claim coding (ADA CDT codes) and ICD-10 diagnosis coding.

Guidelines:
- Extract ALL procedures mentioned, even if described informally
- Map procedures to ADA CDT codes when possible (e.g., "panoramic x-ray" → D0330)
- Map diagnoses to ICD-10 codes when possible
- For sentiment, assess how the patient described their experience/symptoms
- Flag any missing information that would be needed for complete claim coding
- Return ONLY valid JSON matching the schema provided. No markdown, no explanation."""

EXTRACTION_PROMPT = """Extract clinical entities from the following dental note.

Note:
\"\"\"
{note}
\"\"\"

Return a JSON object matching this schema:
{format_instructions}"""


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class ClinicalNLPPipeline:
    """
    LangChain-powered pipeline for structured entity extraction from dental notes.

    Usage:
        pipeline = ClinicalNLPPipeline(model="gpt-4o", temperature=0)
        result = pipeline.extract("Pt presents with pain #14 MOD caries...")
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.0,
        max_tokens: int = 1500,
        max_retries: int = 2,
    ):
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=max_retries,
        )
        self.parser = PydanticOutputParser(pydantic_object=StructuredClinicalNote)

        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
            HumanMessagePromptTemplate.from_template(
                EXTRACTION_PROMPT,
                input_variables=["note", "format_instructions"],
            ),
        ])

        self.chain = LLMChain(llm=self.llm, prompt=self.prompt)

    def extract(self, note: str) -> StructuredClinicalNote:
        """
        Extract structured entities from a single dental note.

        Args:
            note: Raw free-text dental note

        Returns:
            StructuredClinicalNote with procedures, diagnoses, sentiment, etc.
        """
        format_instructions = self.parser.get_format_instructions()

        with get_openai_callback() as cb:
            raw_output = self.chain.run(
                note=note,
                format_instructions=format_instructions,
            )
            logger.debug(
                "Tokens used: %d prompt + %d completion = %d total ($%.4f)",
                cb.prompt_tokens, cb.completion_tokens, cb.total_tokens, cb.total_cost,
            )

        try:
            result = self.parser.parse(raw_output)
        except Exception as e:
            logger.warning("Parser failed, attempting JSON repair: %s", e)
            result = self._fallback_parse(raw_output, note)

        result.raw_note_excerpt = note[:200]
        return result

    def extract_batch(
        self, notes: list[str], show_progress: bool = True
    ) -> list[StructuredClinicalNote]:
        """Process a batch of notes, returning results in order."""
        results = []
        for i, note in enumerate(notes):
            if show_progress and i % 10 == 0:
                logger.info("Processing note %d/%d...", i + 1, len(notes))
            try:
                results.append(self.extract(note))
            except Exception as e:
                logger.error("Failed on note %d: %s", i, e)
                results.append(StructuredClinicalNote(missing_information=["extraction_failed"]))
        return results

    def _fallback_parse(self, raw: str, original_note: str) -> StructuredClinicalNote:
        """Attempt to salvage partial JSON from malformed LLM output."""
        try:
            # Strip markdown code fences if present
            clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            data = json.loads(clean)
            return StructuredClinicalNote(**data)
        except Exception:
            return StructuredClinicalNote(
                missing_information=["parse_error"],
                raw_note_excerpt=original_note[:200],
            )


class ClaimCodingSuggester:
    """
    Post-processes StructuredClinicalNote to generate claim coding suggestions
    with confidence scores, surfacing potential billing gaps.
    """

    # Heuristic ADA code rules (supplement LLM extraction)
    PROCEDURE_CODE_MAP = {
        "extraction": "D7140",
        "simple extraction": "D7140",
        "surgical extraction": "D7210",
        "crown": "D2740",
        "filling": "D2391",
        "composite": "D2391",
        "amalgam": "D2160",
        "root canal": "D3330",
        "cleaning": "D1110",
        "prophylaxis": "D1110",
        "panoramic": "D0330",
        "bitewing": "D0274",
        "periapical": "D0220",
        "implant": "D6010",
        "scaling": "D4341",
    }

    def suggest_codes(self, note: StructuredClinicalNote) -> list[dict[str, Any]]:
        suggestions = []
        for proc in note.procedures:
            code = proc.ada_code
            if not code:
                # Heuristic fallback
                desc_lower = proc.description.lower()
                for keyword, fallback_code in self.PROCEDURE_CODE_MAP.items():
                    if keyword in desc_lower:
                        code = fallback_code
                        break

            suggestions.append({
                "description": proc.description,
                "suggested_ada_code": code,
                "tooth": proc.tooth_location.tooth_number if proc.tooth_location else None,
                "confidence": proc.confidence,
                "needs_review": code is None or proc.confidence < 0.7,
            })

        return suggestions
