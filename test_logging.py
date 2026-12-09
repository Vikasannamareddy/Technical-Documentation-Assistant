
from app.core.logging import setup_logging, get_logger

# Initialize logging
setup_logging()

# Create logger
logger = get_logger(__name__)

logger.debug("Debug message: Application started")
logger.info("RAG application initialized successfully")
logger.warning("Document contains an unusually large number of pages")
logger.error("Document ingestion failed")

try:
    result = 10 / 0
except ZeroDivisionError:
    logger.exception("An exception occurred during processing")
