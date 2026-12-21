from app.api.application import create_app
from app.api.lifecycle import rag_service_lifespan
app=create_app(
    service_factory=rag_service_lifespan
)