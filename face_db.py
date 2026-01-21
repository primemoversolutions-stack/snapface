# face_db.py
import os
import pickle
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

MAX_SAMPLES_PER_PERSON = 10000


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v) + 1e-9)
    return (v / n).astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = _l2_normalize(a)
    b = _l2_normalize(b)
    return float(np.dot(a, b))


def _sim_to_percent(sim: float) -> float:
    p = (sim + 1.0) * 50.0
    if p < 0.0:
        p = 0.0
    if p > 100.0:
        p = 100.0
    return float(p)


class FaceDatabase:
    """
    Stores registered persons and their embeddings.

    Each record:
      {
        "id": int,
        "name": str,
        "embeddings": List[np.ndarray],
        "mean_embedding": np.ndarray or None,
        "code": str (optional),
        "person_type": str (optional)
      }
    """

    def __init__(self, db_path: str = "data/face_db.pkl"):
        self.db_path = db_path
        self.records: List[Dict[str, Any]] = []
        self._next_id: int = 0

        self._mean_matrix: Optional[np.ndarray] = None
        self._valid_indices: Optional[np.ndarray] = None

        folder = os.path.dirname(db_path)
        if folder and not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)

    # load and save

    def load(self):
        if not os.path.exists(self.db_path):
            self.records = []
            self._next_id = 0
            self._rebuild_cache()
            return

        with open(self.db_path, "rb") as f:
            obj = pickle.load(f)

        self.records = obj.get("records", [])
        self._next_id = obj.get("next_id", len(self.records))

        for rec in self.records:
            self._normalize_record(rec)

        self._sync_next_id()
        self._rebuild_cache()

    def save(self):
        with open(self.db_path, "wb") as f:
            pickle.dump({"records": self.records, "next_id": self._next_id}, f)

    def is_empty(self) -> bool:
        return len(self.records) == 0

    # public cache api used by webcam.py

    def rebuild_index(self):
        self._rebuild_cache()

    def rebuild_cache(self):
        self._rebuild_cache()

    def build_cache(self):
        self._rebuild_cache()

    def build_index(self):
        self._rebuild_cache()

    def refresh(self):
        self._rebuild_cache()

    def prepare(self):
        self._rebuild_cache()

    def update_index(self):
        self._rebuild_cache()

    # internal cache helpers

    def _sync_next_id(self):
        mx = -1
        for rec in (self.records or []):
            try:
                mx = max(mx, int(rec.get("id", -1)))
            except Exception:
                continue

        if mx >= 0:
            self._next_id = max(int(self._next_id or 0), mx + 1)
        else:
            self._next_id = max(int(self._next_id or 0), 0)

    def _rebuild_cache(self):
        means = []
        indices = []

        for rec in (self.records or []):
            if rec.get("mean_embedding", None) is None:
                try:
                    if rec.get("embeddings"):
                        self._recompute_mean(rec)
                except Exception:
                    pass

        for idx, rec in enumerate(self.records):
            m = rec.get("mean_embedding")
            if m is None:
                continue
            m = np.asarray(m, dtype=np.float32)
            means.append(_l2_normalize(m))
            indices.append(idx)

        if means:
            self._mean_matrix = np.stack(means, axis=0).astype(np.float32)
            self._valid_indices = np.asarray(indices, dtype=np.int32)
        else:
            self._mean_matrix = None
            self._valid_indices = None

        self._sync_next_id()

    # helpers
    def _find_record_index_by_code(self, code: str) -> Optional[int]:
        code = (code or "").strip()
        if not code:
            return None
        for i, rec in enumerate(self.records):
            if str(rec.get("code", "")).strip() == code:
                return i
        return None


    def update_person_meta_by_code(self, person_code: str, new_name: str, new_person_type: str) -> bool:
        idx = self._find_record_index_by_code(person_code)
        if idx is None:
            return False

        self.records[idx]["name"] = (new_name or "").strip()
        self.records[idx]["person_type"] = (new_person_type or "").strip().lower() or "employee"

        self._persist_and_rebuild()
        return True



    def rename_person_code(self, old_code: str, new_code: str) -> bool:
        old_code = (old_code or "").strip()
        new_code = (new_code or "").strip()
        if not old_code or not new_code:
            return False

        idx = self._find_record_index_by_code(old_code)
        if idx is None:
            return False

        # prevent duplicates
        existing = self._find_record_index_by_code(new_code)
        if existing is not None and existing != idx:
            return False

        self.records[idx]["code"] = new_code
        self._persist_and_rebuild()
        return True



    def upsert_person_meta_only(self, person_code: str, name: str, person_type: str) -> bool:
        code = (person_code or "").strip()
        if not code:
            return False

        idx = self._find_record_index_by_code(code)

        if idx is not None:
            self.records[idx]["name"] = (name or "").strip()
            self.records[idx]["person_type"] = (person_type or "").strip().lower() or "employee"
            self.save()
            self._rebuild_cache()
            return True

        # create placeholder record (0 samples) so Face DB shows same name and type
        rec_id = int(self._next_id or 0)
        self._next_id = rec_id + 1

        rec = {
            "id": rec_id,
            "name": (name or "").strip(),
            "code": code,
            "person_type": (person_type or "").strip().lower() or "employee",
            "embeddings": [],
            "mean_embedding": None,
        }
        self.records.append(rec)

        self._persist_and_rebuild()
        return True

    def _normalize_record(self, rec: Dict[str, Any]):
        rec.setdefault("code", "")
        rec.setdefault("person_type", "employee")

        emb_field = rec.get("embeddings", [])
        new_list: List[np.ndarray] = []

        if isinstance(emb_field, np.ndarray):
            for row in emb_field:
                new_list.append(_l2_normalize(np.array(row, dtype=np.float32)))
        elif isinstance(emb_field, list):
            for e in emb_field:
                new_list.append(_l2_normalize(np.array(e, dtype=np.float32)))

        if len(new_list) > MAX_SAMPLES_PER_PERSON:
            new_list = new_list[-MAX_SAMPLES_PER_PERSON:]

        rec["embeddings"] = new_list
        self._recompute_mean(rec)


    def _persist_and_rebuild(self):
        self.save()
        self._rebuild_cache()




    def _recompute_mean(self, rec: Dict[str, Any]):
        if not rec.get("embeddings"):
            rec["mean_embedding"] = None
            return

        stack = np.stack(rec["embeddings"], axis=0).astype(np.float32)
        mean_emb = stack.mean(axis=0).astype(np.float32)
        rec["mean_embedding"] = _l2_normalize(mean_emb)

    # add or update

    def add_or_update_person(self, name: str, embeddings: List[np.ndarray]) -> Tuple[bool, int, int]:
        name_clean = name.strip()
        clean_embs: List[np.ndarray] = [
            _l2_normalize(np.array(e, dtype=np.float32)) for e in embeddings
        ]

        for rec in self.records:
            if rec.get("name", "").strip().lower() == name_clean.lower():
                rec.setdefault("embeddings", [])
                rec["embeddings"].extend(clean_embs)

                if len(rec["embeddings"]) > MAX_SAMPLES_PER_PERSON:
                    rec["embeddings"] = rec["embeddings"][-MAX_SAMPLES_PER_PERSON:]

                self._recompute_mean(rec)
                self.save()
                self._rebuild_cache()
                return True, int(rec.get("id", -1)), len(rec["embeddings"])

        if len(clean_embs) > MAX_SAMPLES_PER_PERSON:
            clean_embs = clean_embs[-MAX_SAMPLES_PER_PERSON:]

        rec_id = int(self._next_id or 0)
        self._next_id = rec_id + 1

        rec: Dict[str, Any] = {
            "id": rec_id,
            "name": name_clean,
            "code": "",
            "person_type": "employee",
            "embeddings": clean_embs,
            "mean_embedding": None,
        }

        self._recompute_mean(rec)
        self.records.append(rec)

        self.save()
        self._rebuild_cache()
        return False, rec_id, len(rec["embeddings"])

    # matching

    def match_best(self, embedding: np.ndarray) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
        if self._mean_matrix is None or self._valid_indices is None:
            return None, None

        emb = _l2_normalize(np.array(embedding, dtype=np.float32))

        scores = self._mean_matrix @ emb
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        rec_idx = int(self._valid_indices[best_idx])
        best_rec = self.records[rec_idx]
        return best_rec, best_score

    def top_similar_people(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
        exclude_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if self._mean_matrix is None or self._valid_indices is None:
            return []

        emb = _l2_normalize(np.array(embedding, dtype=np.float32))
        scores = (self._mean_matrix @ emb).astype(np.float32)

        order = np.argsort(-scores)
        results: List[Dict[str, Any]] = []

        exclude_lower = exclude_name.strip().lower() if exclude_name else None

        for idx in order:
            rec_idx = int(self._valid_indices[int(idx)])
            rec = self.records[rec_idx]

            nm = str(rec.get("name", ""))
            if exclude_lower and nm.strip().lower() == exclude_lower:
                continue

            s = float(scores[int(idx)])
            results.append(
                {
                    "id": int(rec.get("id", -1)),
                    "name": nm,
                    "code": (rec.get("code") or "").strip(),
                    "score": s,
                    "percent": round(_sim_to_percent(s), 2),
                }
            )

            if len(results) >= int(top_k):
                break

        return results
    def add_or_update_person_by_code(
        self,
        person_code: str,
        name: str,
        person_type: str,
        embeddings: List[np.ndarray],
    ) -> Tuple[bool, int, int]:
        code = (person_code or "").strip()
        if not code:
            # fallback to name based
            return self.add_or_update_person(name, embeddings)

        clean_embs: List[np.ndarray] = [
            _l2_normalize(np.array(e, dtype=np.float32)) for e in (embeddings or [])
        ]

        idx = self._find_record_index_by_code(code)
        if idx is not None:
            rec = self.records[idx]
            rec["name"] = (name or "").strip()
            rec["person_type"] = (person_type or "").strip().lower() or "employee"

            rec.setdefault("embeddings", [])
            rec["embeddings"].extend(clean_embs)

            if len(rec["embeddings"]) > MAX_SAMPLES_PER_PERSON:
                rec["embeddings"] = rec["embeddings"][-MAX_SAMPLES_PER_PERSON:]

            self._recompute_mean(rec)
            self.save()
            self._rebuild_cache()
            return True, int(rec.get("id", -1)), len(rec["embeddings"])

        # create new record
        rec_id = int(self._next_id or 0)
        self._next_id = rec_id + 1

        rec: Dict[str, Any] = {
            "id": rec_id,
            "name": (name or "").strip(),
            "code": code,
            "person_type": (person_type or "").strip().lower() or "employee",
            "embeddings": clean_embs[-MAX_SAMPLES_PER_PERSON:] if len(clean_embs) > MAX_SAMPLES_PER_PERSON else clean_embs,
            "mean_embedding": None,
        }
        self._recompute_mean(rec)
        self.records.append(rec)

        self.save()
        self._rebuild_cache()
        return False, rec_id, len(rec["embeddings"])

    # list delete clear replace

    def list_persons(self) -> List[Tuple[int, str, int]]:
        return [
            (int(rec.get("id", -1)), rec.get("name", ""), len(rec.get("embeddings", [])))
            for rec in self.records
        ]

    def remove_person_by_id(self, person_id: int) -> bool:
        before = len(self.records)
        self.records = [r for r in self.records if int(r.get("id", -999999)) != int(person_id)]
        removed = len(self.records) < before
        if removed:
            self.save()
            self._rebuild_cache()
        return removed

    def remove_person_by_name(self, name: str) -> bool:
        name_lower = name.strip().lower()
        before = len(self.records)
        self.records = [
            r for r in self.records if str(r.get("name", "")).strip().lower() != name_lower
        ]
        removed = len(self.records) < before
        if removed:
            self.save()
            self._rebuild_cache()
        return removed

    def clear(self):
        self.records = []
        self._next_id = 0
        self.save()
        self._rebuild_cache()

    def replace_person_embeddings(self, name: str, embeddings: List[np.ndarray]) -> bool:
        name_clean = name.strip()
        clean_embs: List[np.ndarray] = [
            _l2_normalize(np.array(e, dtype=np.float32)) for e in embeddings
        ]

        if len(clean_embs) > MAX_SAMPLES_PER_PERSON:
            clean_embs = clean_embs[-MAX_SAMPLES_PER_PERSON:]

        for rec in self.records:
            if str(rec.get("name", "")).strip().lower() == name_clean.lower():
                rec["embeddings"] = clean_embs
                self._recompute_mean(rec)
                self.save()
                self._rebuild_cache()
                return True

        return False
