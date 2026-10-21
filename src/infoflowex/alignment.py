"""Ontology-guided label alignment.

The paper uses frozen CODER embeddings followed by a trainable MLP.  The
implementation below exposes that exact path when ``sentence-transformers`` and
PyTorch are installed, while providing a deterministic lexical fallback so
corpus preparation and tests work on a CPU-only machine.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Iterable, Mapping, Sequence

from .schema import ENTITY_SCHEMAS, resolve_schema


_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _features(text: str) -> Counter[str]:
    text = text.lower().replace("-", " ").replace("/", " ")
    words = list(_WORD_RE.findall(text))
    feats = Counter(words)
    feats.update("#" + text[i : i + 2] for i in range(max(0, len(text) - 1)))
    return feats


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class AlignmentResult:
    label: str
    canonical: str
    score: float
    method: str


class OntologyAligner:
    """Map source labels to one of 25 entity ontology categories."""

    def __init__(self, *, model_name: str = "GanjinZero/UMLSBert_ENG", threshold: float = 0.22):
        self.model_name = model_name
        self.threshold = threshold
        self._embedding_model = None
        self._ontology_embeddings = None
        self._classifier = None
        self._classifier_classes = None
        self._lexical = {
            s.name: _features(" ".join((s.name, s.definition, *s.aliases, *s.examples)))
            for s in ENTITY_SCHEMAS
        }

    def _load_embeddings(self) -> bool:
        if self._embedding_model is not None:
            return True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError:
            return False
        self._embedding_model = SentenceTransformer(self.model_name)
        descriptions = [" ".join((s.name, s.definition, *s.aliases)) for s in ENTITY_SCHEMAS]
        self._ontology_embeddings = self._embedding_model.encode(descriptions, normalize_embeddings=True)
        return True

    def align(self, label: str, *, use_embeddings: bool = True) -> AlignmentResult:
        """Align one source label; unknown labels are retained for audit."""
        canonical = resolve_schema(label)
        if canonical in self._lexical and canonical != label:
            return AlignmentResult(label, canonical, 1.0, "alias")
        if use_embeddings and self._load_embeddings():
            import numpy as np  # type: ignore
            query = self._embedding_model.encode([label], normalize_embeddings=True)[0]
            if self._classifier is not None:
                if hasattr(self._classifier, "predict_proba"):
                    probs = self._classifier.predict_proba([query])[0]
                    idx = int(np.argmax(probs)); score = float(probs[idx])
                else:
                    import torch  # type: ignore
                    idx = int(self._classifier(torch.tensor([query], dtype=torch.float32)).argmax(dim=-1).item())
                    score = 1.0
                canonical = str(self._classifier_classes[idx])
                return AlignmentResult(label, canonical if score >= self.threshold else "Unknown", score, "coder-mlp")
            scores = self._ontology_embeddings @ query
            idx = int(np.argmax(scores))
            score = float(scores[idx])
            if score >= self.threshold:
                return AlignmentResult(label, ENTITY_SCHEMAS[idx].name, score, "coder-embedding")
        query_features = _features(label)
        scores = [(name, _cosine(query_features, features)) for name, features in self._lexical.items()]
        name, score = max(scores, key=lambda x: x[1])
        if score < self.threshold:
            return AlignmentResult(label, "Unknown", score, "lexical")
        return AlignmentResult(label, name, score, "lexical")


    def fit_mlp(self, texts: Sequence[str], labels: Sequence[str], *, epochs: int = 20, learning_rate: float = 1e-3, seed: int = 42) -> "OntologyAligner":
        """Train the paper's trainable classifier on frozen biomedical embeddings.

        PyTorch is preferred (a two-layer MLP); scikit-learn's MLPClassifier is
        accepted as a lightweight alternative. The encoder remains frozen.
        """
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must be non-empty and have equal length")
        if not self._load_embeddings():
            raise RuntimeError("fit_mlp requires sentence-transformers and a biomedical encoder")
        import numpy as np  # type: ignore
        classes = sorted({resolve_schema(x) for x in labels})
        if any(x not in {s.name for s in ENTITY_SCHEMAS} for x in classes):
            raise ValueError("alignment labels must be canonical entity schema names")
        encoded = self._embedding_model.encode(list(texts), normalize_embeddings=True)
        y = np.asarray([classes.index(resolve_schema(x)) for x in labels])
        try:
            from sklearn.neural_network import MLPClassifier  # type: ignore
            self._classifier = MLPClassifier(hidden_layer_sizes=(256,), learning_rate_init=learning_rate, max_iter=epochs, random_state=seed).fit(encoded, y)
        except ImportError:
            try:
                import torch  # type: ignore
                torch.manual_seed(seed)
                self._classifier = torch.nn.Sequential(torch.nn.Linear(encoded.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, len(classes)))
                optimizer = torch.optim.AdamW(self._classifier.parameters(), lr=learning_rate)
                features = torch.tensor(encoded, dtype=torch.float32); targets = torch.tensor(y, dtype=torch.long)
                self._classifier.train()
                for _ in range(epochs):
                    optimizer.zero_grad(); loss = torch.nn.functional.cross_entropy(self._classifier(features), targets); loss.backward(); optimizer.step()
            except ImportError as exc:
                raise RuntimeError("fit_mlp requires scikit-learn or torch") from exc
        self._classifier_classes = classes
        return self

    def align_many(self, labels: Iterable[str], *, use_embeddings: bool = True) -> list[AlignmentResult]:
        return [self.align(label, use_embeddings=use_embeddings) for label in labels]

    def align_records(self, records: Sequence[dict], *, use_embeddings: bool = True) -> list[dict]:
        """Return records with entity labels replaced by canonical names."""
        out = []
        for record in records:
            copy = dict(record)
            ents = []
            for entity in record.get("entities", []):
                item = dict(entity)
                result = self.align(str(item.get("label", item.get("type", "Unknown"))), use_embeddings=use_embeddings)
                item["label"] = result.canonical
                item["alignment_score"] = round(result.score, 6)
                item["alignment_method"] = result.method
                ents.append(item)
            copy["entities"] = ents
            rels = []
            for relation in record.get("relations", []):
                item = dict(relation)
                item["label"] = resolve_schema(str(item.get("label", item.get("type", "Unknown"))))
                rels.append(item)
            copy["relations"] = rels
            out.append(copy)
        return out


def alignment_report(records: Sequence[dict]) -> dict:
    labels = Counter()
    canonical = Counter()
    methods = Counter()
    for record in records:
        for entity in record.get("entities", []):
            labels[str(entity.get("source_label", entity.get("label", "Unknown")))] += 1
            canonical[str(entity.get("label", "Unknown"))] += 1
            methods[str(entity.get("alignment_method", "none"))] += 1
    return {"source_labels": labels, "canonical_labels": canonical, "methods": methods}
