"""The optional service map: which service calls which.

Logs show what broke and when, but rarely who depends on whom. Without that, the model has to guess, and can link two
unrelated problems. Whoever runs the tool can pass a JSON file: {"frontend": ["api-gateway"], "api-gateway": []}
"""

from pathlib import Path

from pydantic import TypeAdapter

ServiceMap = dict[str, list[str]]  # service -> the services it calls directly


def load_service_map(path: Path) -> ServiceMap:
    """Raises pydantic.ValidationError if the file is not an object of string lists."""
    return TypeAdapter(ServiceMap).validate_json(path.read_text())


def render_service_map(service_map: ServiceMap) -> str:
    return "\n".join(f"{service} calls: {', '.join(calls) or 'nothing'}" for service, calls in service_map.items())
