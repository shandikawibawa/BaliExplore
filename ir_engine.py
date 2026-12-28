"""Information-retrieval pipeline for the BaliExplore PDF collection."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional

import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.Stemmer import Stemmer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = PROJECT_DIR / "documents"
INDEX_CACHE_FILENAME = ".baliexplore_index_cache.json"
INDEX_CACHE_VERSION = 2
_nltk_lock = threading.Lock()


class _SetDictionary:
    """O(1) set-backed dictionary compatible with Sastrawi's Stemmer."""

    def __init__(self, words: Iterable[str]) -> None:
        self._words = frozenset(word for word in words if word and word.strip())

    def contains(self, word: str) -> bool:
        return word in self._words

    def count(self) -> int:
        return len(self._words)


@lru_cache(maxsize=1)
def _indonesian_stopwords() -> frozenset[str]:
    """Load NLTK's Indonesian stopwords, downloading the corpus only if absent."""
    with _nltk_lock:
        try:
            nltk.data.find("corpora/stopwords")
        except LookupError:
            if not nltk.download("stopwords", quiet=True):
                raise RuntimeError(
                    "NLTK stopwords tidak tersedia dan gagal diunduh. "
                    "Periksa koneksi internet atau instal corpus stopwords."
                )
        try:
            return frozenset(stopwords.words("indonesian"))
        except LookupError as exc:
            raise RuntimeError(
                "Corpus stopwords NLTK tidak dapat dibaca setelah pemeriksaan."
            ) from exc


@lru_cache(maxsize=1)
def _stemmer() -> Stemmer:
    factory = StemmerFactory()
    dictionary = _SetDictionary(factory.get_words())
    return Stemmer(dictionary)


@lru_cache(maxsize=16384)
def _stem_token(token: str) -> str:
    return _stemmer().stem(token)


def preprocess_text(text: str) -> list[str]:
    """Normalize Indonesian text into stemmed, non-stopword tokens."""
    folded = unicodedata.normalize("NFKD", (text or "").lower())
    stripped = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")
    tokens = re.findall(r"[^\W_]+", stripped, flags=re.UNICODE)
    stop_words = _indonesian_stopwords()
    result: list[str] = []
    for token in tokens:
        if token in stop_words:
            continue
        for part in _stem_token(token).split():
            if part and part not in stop_words:
                result.append(part)
    return result


def _resolve_metadata_path(documents_dir: Path = DOCUMENTS_DIR) -> Path:
    resolved_dir = documents_dir.resolve()
    candidates = (
        resolved_dir / "metadata.json",
        resolved_dir.parent / "metadata.json",
    )
    metadata_path = next((path for path in candidates if path.is_file()), None)
    if metadata_path is None:
        raise FileNotFoundError(
            f"metadata.json tidak ditemukan di {resolved_dir} maupun {resolved_dir.parent}."
        )
    return metadata_path


def load_metadata(
    project_dir: Path = PROJECT_DIR,
    metadata_path: Optional[Path] = None,
) -> dict[str, dict[str, Any]]:
    """Read metadata from an explicit path, documents/, or the project root."""
    target_path = (
        metadata_path
        if metadata_path is not None
        else _resolve_metadata_path(project_dir / "documents")
    )

    try:
        with target_path.open("r", encoding="utf-8") as metadata_file:
            records = json.load(metadata_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Gagal membaca {target_path}: {exc}") from exc

    if not isinstance(records, list):
        raise ValueError(f"Format {target_path} harus berupa daftar metadata.")

    metadata_by_filename: dict[str, dict[str, Any]] = {}
    for record in records:
        if isinstance(record, dict) and isinstance(record.get("filename"), str):
            metadata_by_filename[record["filename"]] = record
    return metadata_by_filename


def _compute_corpus_fingerprint(
    pdf_paths: list[Path],
    metadata_path: Path,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"v={INDEX_CACHE_VERSION}\n".encode("utf-8"))
    meta_stat = metadata_path.stat()
    hasher.update(
        f"meta:{metadata_path.name}:{meta_stat.st_size}:{meta_stat.st_mtime_ns}\n".encode(
            "utf-8"
        )
    )
    for pdf_path in pdf_paths:
        stat = pdf_path.stat()
        hasher.update(
            f"pdf:{pdf_path.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode("utf-8")
        )
    return hasher.hexdigest()


def corpus_fingerprint(documents_dir: Path = DOCUMENTS_DIR) -> str:
    """Compute a SHA-256 fingerprint for PDFs and metadata in documents_dir."""
    resolved_dir = documents_dir.resolve()
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Folder dokumen tidak ditemukan: {resolved_dir}")
    metadata_path = _resolve_metadata_path(resolved_dir)
    pdf_paths = sorted(resolved_dir.glob("*.pdf"))
    return _compute_corpus_fingerprint(pdf_paths, metadata_path)


def _extract_with_pdfplumber(pdf_path: Path) -> str:
    import pdfplumber

    with pdfplumber.open(str(pdf_path)) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages).strip()


def _extract_with_pypdf(pdf_path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


def extract_pdf_text(pdf_path: Path) -> tuple[str, Optional[str]]:
    """Extract text with pdfplumber, falling back to pypdf on failure/empty text."""
    errors: list[str] = []
    for extractor in (_extract_with_pdfplumber, _extract_with_pypdf):
        try:
            text = extractor(pdf_path)
            if text.strip():
                return text, None
            errors.append(f"{extractor.__name__}: teks kosong")
        except Exception as exc:
            errors.append(f"{extractor.__name__}: {exc}")

    return "", " | ".join(errors)


@dataclass
class Document:
    doc_id: str
    filename: str
    title: str
    category: str
    source: str
    path: Path
    text: str
    tokens: list[str]
    extraction_error: Optional[str] = None


@dataclass
class SearchResult:
    document: Document
    score: float


class BaliExploreSearch:
    """Load PDFs, build an inverted index and TF-IDF search model."""

    def __init__(
        self,
        documents_dir: Path = DOCUMENTS_DIR,
        use_cache: bool = True,
    ) -> None:
        self.documents_dir = documents_dir.resolve()
        if not self.documents_dir.is_dir():
            raise FileNotFoundError(
                f"Folder dokumen tidak ditemukan: {self.documents_dir}"
            )

        metadata_path = _resolve_metadata_path(self.documents_dir)
        metadata = load_metadata(metadata_path=metadata_path)
        pdf_paths = sorted(self.documents_dir.glob("*.pdf"))
        fingerprint = _compute_corpus_fingerprint(pdf_paths, metadata_path)
        cache_path = self.documents_dir / INDEX_CACHE_FILENAME

        self.documents: list[Document] = []
        self.inverted_index: dict[str, dict[str, int]] = defaultdict(dict)
        self._doc_index_by_id: dict[str, int] = {}

        cached_docs = self._load_cache(cache_path, fingerprint) if use_cache else None
        if cached_docs is not None:
            self.documents = cached_docs
        else:
            for pdf_path in pdf_paths:
                record = metadata.get(pdf_path.name, {})
                text, extraction_error = extract_pdf_text(pdf_path)
                tokens = preprocess_text(text)
                document = Document(
                    doc_id=str(record.get("doc_id") or pdf_path.stem),
                    filename=pdf_path.name,
                    title=str(record.get("title") or pdf_path.stem.replace("_", " ")),
                    category=str(record.get("category") or "Tidak dikategorikan"),
                    source=str(record.get("source") or "Tidak tersedia"),
                    path=pdf_path.resolve(),
                    text=text,
                    tokens=tokens,
                    extraction_error=extraction_error,
                )
                self.documents.append(document)
            if use_cache and not self.extraction_failures:
                self._save_cache(cache_path, fingerprint, self.documents)

        for idx, document in enumerate(self.documents):
            if document.doc_id in self._doc_index_by_id:
                raise ValueError(
                    f"Duplicate doc_id ditemukan di korpus: {document.doc_id}"
                )
            self._doc_index_by_id[document.doc_id] = idx
            for token, frequency in Counter(document.tokens).items():
                self.inverted_index[token][document.doc_id] = frequency

        processed_documents = [" ".join(document.tokens) for document in self.documents]
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[Any] = None
        if any(processed_documents):
            self.vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
            self.tfidf_matrix = self.vectorizer.fit_transform(processed_documents)

    def _load_cache(
        self,
        cache_path: Path,
        fingerprint: str,
    ) -> Optional[list[Document]]:
        if not cache_path.is_file():
            return None
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        if payload.get("fingerprint") != fingerprint:
            return None
        raw_docs = payload.get("documents")
        if not isinstance(raw_docs, list):
            return None

        documents: list[Document] = []
        try:
            for item in raw_docs:
                if not isinstance(item, dict):
                    return None
                filename = item["filename"]
                if not isinstance(filename, str) or Path(filename).name != filename:
                    return None
                resolved_path = (self.documents_dir / filename).resolve()
                if not resolved_path.is_relative_to(self.documents_dir):
                    return None
                raw_tokens = item["tokens"]
                if not isinstance(raw_tokens, list) or not all(
                    isinstance(tok, str) for tok in raw_tokens
                ):
                    return None
                extraction_error = item.get("extraction_error")
                if extraction_error is not None and not isinstance(extraction_error, str):
                    return None
                documents.append(
                    Document(
                        doc_id=str(item["doc_id"]),
                        filename=filename,
                        title=str(item["title"]),
                        category=str(item["category"]),
                        source=str(item["source"]),
                        path=resolved_path,
                        text=str(item["text"]),
                        tokens=list(raw_tokens),
                        extraction_error=extraction_error,
                    )
                )
        except (KeyError, TypeError, ValueError):
            return None
        return documents

    def _save_cache(
        self,
        cache_path: Path,
        fingerprint: str,
        documents: list[Document],
    ) -> None:
        payload = {
            "version": INDEX_CACHE_VERSION,
            "fingerprint": fingerprint,
            "documents": [
                {
                    "doc_id": doc.doc_id,
                    "filename": doc.filename,
                    "title": doc.title,
                    "category": doc.category,
                    "source": doc.source,
                    "text": doc.text,
                    "tokens": doc.tokens,
                    "extraction_error": doc.extraction_error,
                }
                for doc in documents
            ],
        }
        temp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(cache_path.parent),
                prefix=".baliexplore_cache_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                json.dump(payload, tmp_file, ensure_ascii=False)
                temp_path = Path(tmp_file.name)
            os.replace(temp_path, cache_path)
        except OSError as exc:
            logger.warning("Gagal menyimpan cache indeks ke %s: %s", cache_path, exc)
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def category_counts(self) -> dict[str, int]:
        """Return ordered mapping of category names to document counts."""
        counts: dict[str, int] = {}
        for document in self.documents:
            counts[document.category] = counts.get(document.category, 0) + 1
        return counts

    def documents_by_category(self, category: str) -> list[Document]:
        """Return documents matching the given category."""
        return [doc for doc in self.documents if doc.category == category]

    def search(
        self,
        query: str,
        category: Optional[str] = None,
    ) -> list[SearchResult]:
        query_tokens = preprocess_text(query)
        if not query_tokens or self.vectorizer is None or self.tfidf_matrix is None:
            return []

        candidate_doc_ids: set[str] = set()
        for token in query_tokens:
            candidate_doc_ids.update(self.inverted_index.get(token, {}).keys())
        if not candidate_doc_ids:
            return []

        candidate_indices = sorted(
            self._doc_index_by_id[doc_id]
            for doc_id in candidate_doc_ids
            if category is None
            or self.documents[self._doc_index_by_id[doc_id]].category == category
        )
        if not candidate_indices:
            return []

        query_vector = self.vectorizer.transform([" ".join(query_tokens)])
        if query_vector.nnz == 0:
            return []

        scores = cosine_similarity(
            query_vector,
            self.tfidf_matrix[candidate_indices],
        )[0]
        results = [
            SearchResult(self.documents[doc_idx], float(score))
            for doc_idx, score in zip(candidate_indices, scores)
            if score > 0
        ]
        return sorted(
            results,
            key=lambda result: (-result.score, result.document.doc_id),
        )

    @property
    def extraction_failures(self) -> list[Document]:
        return [document for document in self.documents if document.extraction_error]
