"""
Validates the deploy/docker-compose.yml structure without requiring a GPU or model weights.
"""

import os
import re


COMPOSE_PATH = os.path.join(os.path.dirname(__file__), "..", "deploy", "docker-compose.yml")
ENV_EXAMPLE_PATH = os.path.join(os.path.dirname(__file__), "..", ".env.example")


def _read(path: str) -> str:
    with open(os.path.abspath(path)) as f:
        return f.read()


def test_docker_compose_exists() -> None:
    assert os.path.exists(os.path.abspath(COMPOSE_PATH)), "deploy/docker-compose.yml is missing"


def test_docker_compose_has_vllm_service() -> None:
    content = _read(COMPOSE_PATH)
    assert "apex-vllm" in content, "Expected 'apex-vllm' service in docker-compose.yml"


def test_docker_compose_exposes_port_variable() -> None:
    content = _read(COMPOSE_PATH)
    assert "VLLM_PORT" in content, "Port should be configurable via VLLM_PORT env var"


def test_docker_compose_uses_healthcheck() -> None:
    content = _read(COMPOSE_PATH)
    assert "healthcheck" in content, "Service should declare a healthcheck"


def test_docker_compose_references_hf_token() -> None:
    content = _read(COMPOSE_PATH)
    assert "HF_TOKEN" in content, "HF_TOKEN must be passed through to the container"


def test_docker_compose_mounts_model_cache_volume() -> None:
    content = _read(COMPOSE_PATH)
    assert "model-cache" in content, "Model weights should be persisted in a named volume"


def test_env_example_exists() -> None:
    assert os.path.exists(os.path.abspath(ENV_EXAMPLE_PATH)), ".env.example is missing"


def test_env_example_documents_required_vars() -> None:
    content = _read(ENV_EXAMPLE_PATH)
    for var in ("HF_TOKEN", "MODEL_ID", "MAX_MODEL_LEN", "SERVED_MODEL_NAME", "VLLM_PORT"):
        assert var in content, f".env.example must document {var}"


def test_entrypoint_logs_on_hf_token_presence() -> None:
    entrypoint = os.path.join(os.path.dirname(__file__), "..", "deploy", "entrypoint.sh")
    content = _read(entrypoint)
    assert "HF_TOKEN" in content, "entrypoint.sh must handle HF_TOKEN login"
    assert "huggingface_hub" in content, "entrypoint.sh should use huggingface_hub to login"


def test_docker_compose_passes_api_key() -> None:
    content = _read(COMPOSE_PATH)
    assert "VLLM_API_KEY" in content, "VLLM_API_KEY must be passed to the container for endpoint auth"
    assert "--api-key" in content, "vLLM --api-key flag must be wired in the command"


def test_docker_compose_has_no_new_privileges() -> None:
    content = _read(COMPOSE_PATH)
    assert "no-new-privileges" in content, "security_opt no-new-privileges:true must be set"


def test_env_example_documents_api_key() -> None:
    content = _read(ENV_EXAMPLE_PATH)
    assert "VLLM_API_KEY" in content, ".env.example must document VLLM_API_KEY"
