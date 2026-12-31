from pydantic import BaseModel, Field, model_validator

from app.ingestion.section_classifier import SectionType


class SectionMetadata(BaseModel):

    title: str = Field(min_length=1)

    number: str | None = None

    level: int = Field(ge=1)

    section_type: SectionType = SectionType.UNKNOWN

    path: list[str] = Field(min_length=1)

    start_page: int = Field(ge=1)

    detection_method: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_path(self):

        if self.path[-1] != self.title:
            raise ValueError(
                "Section path must end "
                "with the section title."
            )

        if any(
            not item.strip()
            for item in self.path
        ):
            raise ValueError(
                "Section path cannot contain "
                "empty titles."
            )

        return self


class PageSection(BaseModel):

    start_char: int = Field(ge=0)

    end_char: int = Field(gt=0)

    section: SectionMetadata | None = None

    @model_validator(mode="after")
    def validate_offsets(self):

        if self.end_char <= self.start_char:
            raise ValueError(
                "Section end offset must "
                "exceed start offset."
            )

        return self
