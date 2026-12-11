from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyChunk:
    doc_id: str
    section: str
    title: str
    retrieval_text: str
    citation_source: str
    front_matter_source: str = ""

    @property
    def key(self) -> str:
        return f"{self.doc_id}#{self.section}"
