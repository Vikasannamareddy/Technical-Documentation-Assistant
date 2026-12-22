from app.api.application import create_app
from app.api.lifecycle import rag_service_lifespan
from app.core.observability import configure_json_logging
configure_json_logging()
app=create_app(
    service_factory=rag_service_lifespan
)