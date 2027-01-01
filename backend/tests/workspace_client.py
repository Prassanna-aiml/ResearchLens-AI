from fastapi.testclient import TestClient


class WorkspaceClient(TestClient):
    def __init__(self, app, **options):
        super().__init__(app, **options)
        self.headers["X-ResearchLens-Request"] = "workspace"
