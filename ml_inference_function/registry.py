"""Versioned model registry on the local filesystem.

models/
  CURRENT            # 기본으로 서빙할 버전 이름 한 줄 (예: v1)
  v1/
    model.pkl
    metadata.json    # 피처 목록, 학습 데이터 해시, git 커밋, 검증 지표, model.pkl 해시

서빙할 버전은 환경변수 MODEL_VERSION이 있으면 그것을, 없으면 CURRENT를 따른다.
롤백은 MODEL_VERSION을 이전 버전으로 바꿔 재배포하면 된다.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping

import joblib  # type: ignore

DEFAULT_MODELS_DIR = Path(__file__).with_name("models")


class RegistryError(RuntimeError):
    """모델을 안전하게 불러올 수 없을 때. 서빙 시작 자체를 실패시킨다."""


@dataclass(frozen=True)
class LoadedModel:
    version: str
    model: Any
    metadata: Dict[str, Any]

    @property
    def features(self) -> List[str]:
        return list(self.metadata["features"])


def models_dir(env: Mapping[str, str] = os.environ) -> Path:
    return Path(env.get("MODELS_DIR") or DEFAULT_MODELS_DIR)


def resolve_version(env: Mapping[str, str] = os.environ, base: Path | None = None) -> str:
    base = base or models_dir(env)
    if env.get("MODEL_VERSION"):
        return env["MODEL_VERSION"].strip()
    current = base / "CURRENT"
    if not current.exists():
        raise RegistryError(f"MODEL_VERSION is not set and {current} does not exist")
    return current.read_text(encoding="utf-8").strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_versions(base: Path) -> List[str]:
    return sorted(p.name for p in base.iterdir() if (p / "metadata.json").exists())


def load(version: str, base: Path, known_features: Mapping[str, Any]) -> LoadedModel:
    model_dir = base / version
    meta_path, model_path = model_dir / "metadata.json", model_dir / "model.pkl"
    if not meta_path.exists() or not model_path.exists():
        available = list_versions(base) if base.exists() else []
        raise RegistryError(f"model version '{version}' not found (available: {available})")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("version") != version:
        raise RegistryError(f"metadata version {metadata.get('version')!r} does not match folder '{version}'")

    # 메타데이터와 다른 파일이 올라가는 사고를 막는다.
    actual = sha256_file(model_path)
    if actual != metadata.get("model_sha256"):
        raise RegistryError(f"model.pkl hash mismatch for {version}: {actual} != {metadata.get('model_sha256')}")

    unknown = [f for f in metadata.get("features", []) if f not in known_features]
    if not metadata.get("features") or unknown:
        raise RegistryError(f"{version} uses features without validation rules: {unknown}")

    return LoadedModel(version=version, model=joblib.load(model_path), metadata=metadata)
