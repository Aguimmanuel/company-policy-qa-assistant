from fastapi import FastAPI


def create_app() -> FastAPI:
    """Build the FastAPI application and register its process-health route."""
    app = FastAPI(title="Company Policy Q&A Assistant", version="0.1.0")

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Report health without loading policies or calling the model provider."""
        return {"status": "ok"}

    return app


app = create_app()
