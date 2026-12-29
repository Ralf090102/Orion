"""In place of Chroma's usage statistics. Imports Chroma, which is slow: only Chroma itself loads this."""

from chromadb.telemetry.product import ProductTelemetryClient, ProductTelemetryEvent
from overrides import override


class NoEvents(ProductTelemetryClient):
    """
    Does nothing with the events that Chroma reports with each use of the index.

    Chroma's own class counts them even with the statistics turned off. It does so in a way that raises a
    KeyError at random if several threads use the index at once, and the file or the search is lost.
    """

    @override  # which Chroma insists on
    def capture(self, event: ProductTelemetryEvent) -> None:
        pass
