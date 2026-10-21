"""The InfoFlowEX ontology and schema-conditioned instruction builder.

The paper represents schemas as Python-like classes.  This module keeps that
representation explicit and serialisable so the same schema text can be used
for data preparation, LlamaFactory SFT, and inference-time extraction.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import random
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Schema:
    name: str
    kind: str  # entity or relation
    definition: str
    examples: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    head_type: str | None = None
    tail_type: str | None = None

    def as_python(self) -> str:
        """Render the code-like schema used by the paper's prompt format."""
        if self.kind == "entity":
            examples = ", ".join(repr(x) for x in self.examples[:4])
            return (
                f"@dataclass\nclass {self.name}(Entity):\n"
                f"    \"\"\"{self.definition}\"\"\"\n"
                f"    span: str  # e.g. {examples or repr('example')}"
            )
        return (
            f"@dataclass\nclass {self.name}(Relation):\n"
            f"    \"\"\"{self.definition}\"\"\"\n"
            f"    head: str\n    tail: str"
        )


# BIOS-derived entity categories described in the article (25), plus the
# three manually defined interaction relations (28 total).
ENTITY_SCHEMAS: tuple[Schema, ...] = (
    Schema("ChemicalOrDrug", "entity", "A chemical compound, therapeutic drug, biologic, or pharmaceutical product.", ("aspirin", "cetuximab", "metformin"), ("chemical", "drug", "chemical_or_drug")),
    Schema("ClinicalAttribute", "entity", "A clinical finding, measurement, status, or attribute recorded for a patient.", ("elevated blood pressure", "stage II"), ("clinical_attribute",)),
    Schema("Disease", "entity", "A disease, disorder, syndrome, or pathological condition.", ("colorectal cancer", "leukemia", "type 2 diabetes"), ("disease", "disorder")),
    Schema("Cell", "entity", "A biological cell or named cell type.", ("T cell", "hepatocyte", "stem cell"), ("cell", "cell_type")),
    Schema("NeoplasticProcess", "entity", "A neoplastic, tumor, or cancer-related process.", ("metastasis", "tumor progression"), ("neoplastic_process", "cancer_process")),
    Schema("CellComponent", "entity", "A subcellular structure, organelle, or cell component.", ("nucleus", "mitochondrial membrane"), ("cell_component", "organelle")),
    Schema("Microorganism", "entity", "A microorganism, bacterium, virus, fungus, or parasite.", ("SARS-CoV-2", "E. coli"), ("microorganism", "virus", "bacterium")),
    Schema("CellOrMolecularFunction", "entity", "A cellular, molecular, or biochemical function or activity.", ("DNA repair", "kinase activity"), ("cell_function", "molecular_function")),
    Schema("MentalOrBehavioral", "entity", "A mental, behavioral, or psychiatric condition or behavior.", ("depression", "anxiety"), ("mental_behavioral", "psychiatric")),
    Schema("GeneOrGenome", "entity", "A gene, genomic region, allele, or genome.", ("TP53", "BRCA1", "EGFR"), ("gene", "genome", "gene_or_genome")),
    Schema("Physiology", "entity", "A physiological process, state, or normal biological function.", ("blood coagulation", "heart rate"), ("physiology",)),
    Schema("SignOrSymptom", "entity", "A sign, symptom, complaint, or observable clinical manifestation.", ("headache", "fever", "shortness of breath"), ("symptom", "sign", "sign_or_symptom")),
    Schema("LaboratoryProcedure", "entity", "A laboratory test, assay, measurement, or experimental procedure.", ("PCR", "Western blot", "ELISA"), ("laboratory_procedure", "lab_test")),
    Schema("AnatomicalStructure", "entity", "An anatomical part, organ, tissue, or body structure.", ("liver", "hippocampus", "blood vessel"), ("anatomy", "anatomical_structure")),
    Schema("DiagnosticProcedure", "entity", "A procedure used to diagnose or screen for a condition.", ("MRI", "biopsy", "computed tomography"), ("diagnostic_procedure",)),
    Schema("Individual", "entity", "A human individual, patient, population, or demographic group.", ("patients", "adults", "women"), ("individual", "population")),
    Schema("BodySubstance", "entity", "A bodily fluid, secretion, or biological substance.", ("blood", "serum", "cerebrospinal fluid"), ("body_substance",)),
    Schema("InjuryOrPoisoning", "entity", "An injury, trauma, intoxication, or poisoning event.", ("head injury", "lead poisoning"), ("injury", "poisoning")),
    Schema("Animal", "entity", "An animal, animal species, or experimental animal model.", ("mouse", "zebrafish", "mice"), ("animal", "animal_model")),
    Schema("Device", "entity", "A medical device, instrument, implant, or equipment.", ("pacemaker", "stent"), ("device", "medical_device")),
    Schema("Organism", "entity", "A living organism or species that is not otherwise classified as a microorganism or animal model.", ("human", "Arabidopsis thaliana"), ("organism", "species")),
    Schema("TherapeuticOrPreventiveProcedure", "entity", "A treatment, therapy, surgery, or preventive intervention.", ("chemotherapy", "vaccination", "radiotherapy"), ("therapy", "treatment", "therapeutic_procedure")),
    Schema("ResearchActivity", "entity", "A research, study, or experimental activity.", ("clinical trial", "cohort study"), ("research_activity", "study")),
    Schema("HealthCareActivity", "entity", "A healthcare delivery, care, or administrative activity.", ("hospitalization", "follow-up visit"), ("healthcare_activity",)),
    Schema("Tissue", "entity", "A biological tissue or tissue-level sample.", ("epithelial tissue", "tumor tissue"), ("tissue",)),
)

RELATION_SCHEMAS: tuple[Schema, ...] = (
    Schema("ProteinProteinInteraction", "relation", "A physical or functional interaction between two proteins.", ("binds", "interacts with"), ("ppi", "protein_protein_interaction"), "Protein", "Protein"),
    Schema("DrugTargetInteraction", "relation", "An interaction in which a drug or chemical modulates or binds a biological target.", ("inhibits", "activates", "binds"), ("dti", "drug_target_interaction"), "ChemicalOrDrug", "GeneOrGenome"),
    Schema("DrugDrugSynergy", "relation", "A synergistic, additive, or antagonistic interaction between two drugs or chemicals.", ("synergizes with", "combination"), ("drug_drug_synergy",), "ChemicalOrDrug", "ChemicalOrDrug"),
)

ALL_SCHEMAS: tuple[Schema, ...] = ENTITY_SCHEMAS + RELATION_SCHEMAS
SCHEMA_BY_NAME = {s.name: s for s in ALL_SCHEMAS}
SCHEMA_ALIASES = {a.lower(): s.name for s in ALL_SCHEMAS for a in (s.name, *s.aliases)}


def resolve_schema(name: str) -> str:
    """Resolve a dataset label to a canonical schema name."""
    key = "".join(ch for ch in name.strip().lower() if ch.isalnum() or ch == "_")
    return SCHEMA_ALIASES.get(key, name.strip())


def schema_subset(names: Iterable[str]) -> list[Schema]:
    result = []
    for name in names:
        canonical = resolve_schema(name)
        if canonical in SCHEMA_BY_NAME:
            result.append(SCHEMA_BY_NAME[canonical])
    return result


def build_schema_prompt(schemas: Sequence[Schema], *, include_header: bool = True) -> str:
    """Create the schema block inserted into each LlamaFactory instruction."""
    lines = ["# The following lines describe the biomedical ontology for extraction"] if include_header else []
    lines.extend(s.as_python() for s in schemas)
    return "\n\n".join(lines)


def select_instance_schemas(positive: Iterable[str], *, negative_count: int = 2, seed: int | None = None) -> list[Schema]:
    """Return positive schemas plus a reproducible random negative subset."""
    rng = random.Random(seed)
    positive_names = {resolve_schema(x) for x in positive}
    positives = [s for s in ALL_SCHEMAS if s.name in positive_names]
    candidates = [s for s in ALL_SCHEMAS if s.name not in positive_names]
    negatives = rng.sample(candidates, min(negative_count, len(candidates)))
    return positives + negatives


def schema_catalog_json() -> str:
    return json.dumps([asdict(s) for s in ALL_SCHEMAS], indent=2, ensure_ascii=False)
