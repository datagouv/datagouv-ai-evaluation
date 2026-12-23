import os

from langfuse import Langfuse

_REQUIRED_SETTINGS = (
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
)


def langfuse_client() -> Langfuse:
    """Return a Langfuse client whose server and credentials have been checked.

    All three settings are required: without a base URL the SDK would silently fall
    back to Langfuse Cloud, and without keys it would run as a no-op.

    Creating the client also sets the global OpenTelemetry tracer provider, which is
    how the pydantic-ai spans of the evaluated agent (see task.py) reach Langfuse.
    """
    missing = [name for name in _REQUIRED_SETTINGS if not os.environ.get(name)]
    if missing:
        raise RuntimeError(
            f"Missing Langfuse setting(s): {', '.join(missing)}. "
            "Add them to your .env file (see .env.example)."
        )

    base_url = os.environ["LANGFUSE_BASE_URL"]
    client = Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
        base_url=base_url,
    )
    try:
        authenticated = client.auth_check()
    except Exception as exc:
        raise RuntimeError(
            f"Cannot connect to Langfuse at {base_url}: {exc}. "
            "Is the instance running, and do the keys belong to it?"
        ) from exc
    if not authenticated:
        raise RuntimeError(f"Langfuse at {base_url} rejected the configured keys.")
    return client
