# face_engine.py
import numpy as np
from insightface.app import FaceAnalysis


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v) + 1e-9)
    return (v / n).astype(np.float32)


class FaceEngine:
    """
    InsightFace FaceAnalysis with ONNXRuntime CUDA selection.

    Key update:
    - Only return embedding when InsightFace actually detects a face
    - Pick the best face (highest det_score, tie break by biggest area)
    - Return None when no valid face is found
    """

    def __init__(
        self,
        use_gpu: bool = False,
        model_name: str = "buffalo_l",
        cuda_device_id: int = 0,
        det_size=(640, 640),
        min_det_score: float = 0.55,
    ):
        self.min_det_score = float(min_det_score)

        if use_gpu:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            provider_options = [{"device_id": int(cuda_device_id)}, {}]
            ctx_id = 0
        else:
            providers = ["CPUExecutionProvider"]
            provider_options = None
            ctx_id = -1

        self.app = FaceAnalysis(
            name=model_name,
            providers=providers,
            provider_options=provider_options,
        )
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)

    def detect_faces(self, frame):
        # returns list of Face objects
        return self.app.get(frame)

    def _pick_best_face(self, faces):
        if not faces:
            return None

        best = None
        best_key = None

        for f in faces:
            score = float(getattr(f, "det_score", 0.0) or 0.0)
            if score < self.min_det_score:
                continue

            bbox = getattr(f, "bbox", None)
            if bbox is None:
                area = 0.0
            else:
                x1, y1, x2, y2 = [float(x) for x in bbox]
                area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))

            # sort key: higher score first, then bigger area
            key = (score, area)

            if best is None or key > best_key:
                best = f
                best_key = key

        return best

    def get_embedding_from_frame(self, frame):
        """
        Returns (embedding, face) or (None, None)

        embedding is already normalized.
        """
        faces = self.detect_faces(frame)
        face = self._pick_best_face(faces)
        if face is None:
            return None, None

        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            return None, None

        emb = _l2_normalize(np.array(emb, dtype=np.float32))
        return emb, face

    def get_normalized_embedding(self, face) -> np.ndarray:
        # keeps your old API too
        return _l2_normalize(np.array(face.normed_embedding, dtype=np.float32))
