"""Data ingestion and conversion to the LlamaFactory Alpaca format."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
import re
from typing import Any, Iterable, Iterator, Sequence

from .schema import Schema, build_schema_prompt, select_instance_schemas, resolve_schema


@dataclass
class Entity:
    text: str
    label: str
    start: int | None = None
    end: int | None = None

@dataclass
class Relation:
    head: str
    label: str
    tail: str

@dataclass
class BIERecord:
    id: str
    text: str
    entities: list[Entity]
    relations: list[Relation]
    source: str = "unknown"
    split: str = "train"
    domain: str = "unknown"

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "entities": [asdict(e) for e in self.entities],
            "relations": [asdict(r) for r in self.relations],
            "source": self.source,
            "split": self.split,
            "domain": self.domain,
        }


def _entity_from_dict(item: dict[str, Any], text: str) -> Entity:
    label = str(item.get("label", item.get("type", item.get("entity_type", "Unknown"))))
    value = item.get("text", item.get("span", item.get("mention")))
    start = item.get("start", item.get("offset", item.get("begin")))
    end = item.get("end", item.get("stop"))
    if value is None and start is not None and end is not None:
        value = text[int(start) : int(end)]
    if value is None:
        value = ""
    if start is None and value:
        start = text.find(str(value))
        end = start + len(str(value)) if start >= 0 else None
    return Entity(str(value), label, int(start) if start is not None and int(start) >= 0 else None, int(end) if end is not None else None)


def _relation_from_dict(item: dict[str, Any]) -> Relation:
    head = item.get("head", item.get("source", item.get("arg1", item.get("subject", ""))))
    tail = item.get("tail", item.get("target", item.get("arg2", item.get("object", ""))))
    label = item.get("label", item.get("type", item.get("relation", "Unknown")))
    return Relation(str(head), str(label), str(tail))


def record_from_dict(item: dict[str, Any], index: int = 0) -> BIERecord:
    text = str(item.get("text", item.get("sentence", item.get("document", ""))))
    entities = [_entity_from_dict(x, text) for x in item.get("entities", item.get("annotations", item.get("ner", [])))]
    relations = [_relation_from_dict(x) for x in item.get("relations", item.get("re", []))]
    return BIERecord(
        id=str(item.get("id", item.get("uid", index))), text=text, entities=entities,
        relations=relations, source=str(item.get("source", item.get("dataset", "unknown"))),
        split=str(item.get("split", "train")), domain=str(item.get("domain", "unknown")),
    )


def read_jsonl(path: str | Path) -> list[BIERecord]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if line.strip():
                records.append(record_from_dict(json.loads(line), index))
    return records


def write_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def output_annotation(record: BIERecord) -> str:
    entities = []
    for entity in record.entities:
        entities.append({"type": resolve_schema(entity.label), "span": entity.text})
    relations = []
    for relation in record.relations:
        relations.append({"type": resolve_schema(relation.label), "head": relation.head, "tail": relation.tail})
    result = {"entities": entities, "relations": relations}
    return json.dumps(result, ensure_ascii=False, sort_keys=True)


def to_alpaca(record: BIERecord, *, negative_schema_count: int = 2, seed: int | None = None) -> dict[str, Any]:
    positives = [resolve_schema(e.label) for e in record.entities] + [resolve_schema(r.label) for r in record.relations]
    schemas = select_instance_schemas(positives, negative_count=negative_schema_count, seed=seed)
    instruction = (
        "Extract biomedical entities and relations from the input text. "
        "Return JSON with `entities` and `relations`; preserve exact spans and use only the supplied schema names.\n\n"
        + build_schema_prompt(schemas)
    )
    return {
        "instruction": instruction,
        "system": "You are a precise biomedical information extraction system.",
        "input": f"# The input text\ntext = {record.text!r}",
        "output": output_annotation(record),
        "metadata": {"id": record.id, "source": record.source, "domain": record.domain, "split": record.split},
    }


def make_benchmark(records: Sequence[BIERecord]) -> tuple[list[dict], list[dict]]:
    """Create separate NER and RE JSONL-friendly benchmark records."""
    ner, re_records = [], []
    for record in records:
        base = {"id": record.id, "text": record.text, "source": record.source, "domain": record.domain, "split": record.split}
        ner.append({**base, "entities": [asdict(x) for x in record.entities]})
        re_records.append({**base, "entities": [asdict(x) for x in record.entities], "relations": [asdict(x) for x in record.relations]})
    return ner, re_records
