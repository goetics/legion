"""Pi endpoint admission and discovery."""

from dataclasses import dataclass

from legion.domain.models import Privacy


@dataclass(frozen=True)
class PiModel:
    role: str
    id: str
    effort: str
    tag: str


MODELS = (
    PiModel("legion_pi_ultra", "nvidia/nemotron-3-ultra-550b-a55b:free", "medium", "nvidia"),
    PiModel("legion_pi_super", "nvidia/nemotron-3.5-super-vl:free", "medium", "nvidia"),
    PiModel("legion_pi_lightning", "nvidia/nemotron-3.5-lightning:free", "low", "nvidia/nvfp4"),
    PiModel("legion_pi_particle", "particle-ai/particle-1:free", "low", "particle-ai/fp8"),
)


def eligibility(model: PiModel, endpoint: dict[str, object], privacy: Privacy) -> str | None:
    raise NotImplementedError
