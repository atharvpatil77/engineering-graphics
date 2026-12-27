"""AI Service integration for the Engineering Graphics AI Web Application.

Connects directly to the existing production RAG pipeline:
- HybridKnowledgeRetriever
- CrossEncoderReranker
- Precision signals (HP/VP orientation constraints)
- Configured LLM provider (Explicit Live Gemini or Mock Provider)
- Safe domain filtering and response formatting
"""

from __future__ import annotations

import logging
import re
from typing import Any

from engineering_graphics_ai.config import Settings, settings
from engineering_graphics_ai.knowledge_autocad import (
    format_autocad_context,
    is_autocad_query,
    retrieve_autocad_procedures,
)
from engineering_graphics_ai.models.gemini import ConfigurationError, GeminiProvider, LLMProviderError
from engineering_graphics_ai.models.interfaces import LLMProvider
from engineering_graphics_ai.rag.generator import FakeLLMProvider, RAGGenerationError, RAGGenerator
from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
from engineering_graphics_ai.retrieval.reranker import CrossEncoderReranker
from engineering_graphics_ai.solver import solve_eg_problem

logger = logging.getLogger(__name__)

# Technical keywords and stems indicating an Engineering Graphics / Drawing / Geometry domain query
_EG_KEYWORDS = frozenset({
    # Projections & Views
    "projection", "projections", "projector", "projectors", "project", "projecting",
    "orthographic", "isometric", "oblique", "axonometric", "perspective",
    "view", "views", "elevation", "plan", "front", "top", "side", "profile", "end",
    "first angle", "third angle", "quadrant", "quadrants",
    "reference line", "xy", "axis", "axes", "ground line",

    # Reference Planes & Orientation
    "hp", "vp", "pp", "plane", "planes", "horizontal", "vertical",
    "aip", "avp", "auxiliary", "inclination", "inclined", "angle", "angles",
    "apparent", "true length", "true shape", "true inclination", "tl",
    "trace", "traces", "ht", "vt", "lamina", "laminas", "laminae",

    # Basic Geometry & Construction
    "drawing", "draw", "draws", "drafting", "draft", "sketch", "sketching",
    "point", "points", "line", "lines", "straight line",
    "circle", "circles", "arc", "arcs", "semicircle", "semicircles",
    "polygon", "polygons", "triangle", "triangles", "square", "rectangle",
    "pentagon", "hexagon", "heptagon", "octagon", "decagon",
    "bisect", "bisector", "bisecting", "perpendicular", "parallel",
    "tangent", "tangents", "tangency", "normal", "normals",
    "radius", "radii", "diameter", "diameters", "chord", "circumference",
    "inscribe", "inscribing", "inscribed", "circumscribe", "circumscribed",
    "divide", "dividing", "division", "proportion", "proportional",
    "four-centre", "four centre", "concentric", "eccentric",
    "geometric", "geometrical", "construction", "construct", "constructing",
    "method", "methods", "procedure",

    # Solids & Polyhedra
    "solid", "solids", "prism", "prisms", "pyramid", "pyramids",
    "cylinder", "cylinders", "cone", "cones", "sphere", "spheres",
    "polyhedron", "polyhedra", "tetrahedron", "octahedron", "cube",
    "frustum", "truncated", "generator", "generators", "apex", "vertex", "vertices",
    "base", "slant", "face", "faces", "edge", "edges",

    # Sections & Developments
    "section", "sections", "sectional", "cutting plane", "hatching", "hatch",
    "development", "developments", "unfolding", "lateral surface",
    "parallel line", "radial line", "triangulation", "transition piece",

    # Engineering Curves & Conics
    "curve", "curves", "conic", "conics", "conic section", "eccentricity",
    "ellipse", "ellipses", "parabola", "parabolas", "hyperbola", "hyperbolas",
    "cycloid", "cycloids", "cycloidal", "epicycloid", "hypocycloid", "trochoid",
    "involute", "involutes", "spiral", "spirals", "helix", "helices",
    "directrix", "focus", "foci", "locus", "loci", "asymptote",

    # Scales, Dimensions & Standards
    "scale", "scales", "isometric scale", "plain scale", "diagonal scale",
    "vernier", "vernier scale", "comparative scale", "rf", "representative fraction",
    "dimension", "dimensions", "dimensioning", "lettering", "arrowhead",
    "cad", "bis", "sp-46", "sp 46", "is 962", "sheet", "title block",
})

# Words that strongly indicate out-of-domain conversational / general topics
_OFF_TOPIC_PATTERNS = [
    r"\b(capital of|president of|prime minister|who won|who is|population of|currency of)\b",
    r"\b(weather today|weather in|tell me a joke|write a poem|cook a recipe|recipe for|movie recommendation)\b",
    r"\b(write python code|write java code|write javascript code|sort list in python|react component)\b",
    r"\b(stock price|crypto|bitcoin|ethereum|nfl|nba|football match|world cup|premier league)\b",
    r"^(hi|hello|hey|how are you|good morning|good evening)[\s\!\.\?]*$",
]

NON_EG_RESPONSE = (
    "I'm designed specifically for Engineering Graphics. "
    "Ask me about projections, curves, sections, development, "
    "isometric drawing, or construction methods."
)

INSUFFICIENT_KNOWLEDGE_RESPONSE = (
    "I don't have enough verified Engineering Graphics information "
    "to answer that reliably."
)


class UnconfiguredGeminiProvider:
    """Explicit placeholder when Gemini is configured but credentials are missing."""

    def generate(self, prompt: str) -> str:
        raise ConfigurationError(
            "Gemini API key is not configured. Set EGAI_API_KEY or GEMINI_API_KEY to use live Gemini generation."
        )


class AIService:
    """Singleton service wrapping the production RAG pipeline for the web app."""

    def __init__(self, override_settings: Settings | None = None) -> None:
        self.settings = override_settings or settings
        self.retriever = self._build_retriever()
        self.provider_mode: str = "mock"
        self.provider = self._build_provider()
        self.generator = RAGGenerator(
            retriever=self.retriever,
            provider=self.provider,
        )

    def _build_retriever(self) -> HybridKnowledgeRetriever:
        """Instantiate Hybrid Precision Retrieval by default; CrossEncoder is optional."""
        reranker = CrossEncoderReranker() if self.settings.enable_reranker else None
        logger.info(
            "Initializing HybridKnowledgeRetriever (precision_signals=True, reranker=%s)",
            "CrossEncoderReranker" if reranker else "disabled",
        )
        return HybridKnowledgeRetriever(
            reranker=reranker,
            precision_signals=True,
        )

    def _build_provider(self) -> LLMProvider:
        """Instantiate the configured LLM provider explicitly.

        Mode selection:
        - "gemini": Strictly instantiates GeminiProvider if api_key is present;
                    if api_key is missing, instantiates UnconfiguredGeminiProvider
                    (does NOT silently fall back to FakeLLMProvider).
        - "mock": Strictly instantiates FakeLLMProvider for offline tests / demo.
        - "auto" / default: Uses GeminiProvider if api_key is available, else FakeLLMProvider.
        """
        provider_name = self.settings.llm_provider.lower().strip()

        if provider_name == "gemini":
            if self.settings.api_key:
                model = self.settings.llm_model or "gemini-3.6-flash"
                logger.info("Explicit GeminiProvider mode active (model=%s)", model)
                self.provider_mode = "gemini"
                return GeminiProvider(
                    api_key=self.settings.api_key,
                    model=model,
                    timeout=self.settings.llm_timeout,
                )
            logger.warning("Gemini provider configured without API key.")
            self.provider_mode = "unconfigured_gemini"
            return UnconfiguredGeminiProvider()

        if provider_name == "mock":
            logger.info("Explicit Mock / Test provider mode active.")
            self.provider_mode = "mock"
            return FakeLLMProvider(
                response=(
                    "Based on the Engineering Graphics knowledge corpus:\n\n"
                    "Engineering Graphics is a universal graphical language used by engineers "
                    "to convey geometric and technical specifications with precision."
                )
            )

        # "auto" or other setting: use Gemini if key present, else explicit mock
        if self.settings.api_key:
            model = self.settings.llm_model or "gemini-3.6-flash"
            logger.info("Auto-selected GeminiProvider mode (model=%s)", model)
            self.provider_mode = "gemini"
            return GeminiProvider(
                api_key=self.settings.api_key,
                model=model,
                timeout=self.settings.llm_timeout,
            )

        logger.info("Defaulting to Mock provider mode (no API key present).")
        self.provider_mode = "mock"
        return FakeLLMProvider(
            response=(
                "Based on the Engineering Graphics knowledge corpus:\n\n"
                "Engineering Graphics is a universal graphical language used by engineers "
                "to convey geometric and technical specifications with precision."
            )
        )

    def is_engineering_graphics_query(self, query: str) -> bool:
        """Check whether the user's query pertains to Engineering Graphics."""
        q_lower = query.lower().strip()
        if not q_lower:
            return False

        # Check for explicit off-topic patterns
        for pattern in _OFF_TOPIC_PATTERNS:
            if re.search(pattern, q_lower):
                return False

        # Extract words
        words = set(re.findall(r"\b[a-z0-9_\-]+\b", q_lower))
        if words & _EG_KEYWORDS:
            return True

        # Check for multi-word phrases or substring matches in EG keywords
        if any(k in q_lower for k in _EG_KEYWORDS):
            return True

        return False

    def answer_question(self, question: str) -> dict[str, Any]:
        """Generate a grounded Engineering Graphics answer for the web user.

        Always uses live production RAG + LLM generation (no evaluation cache bypass).
        """
        clean_q = question.strip()
        if not clean_q:
            return {
                "answer": "Please enter an Engineering Graphics question.",
                "status": "error",
            }

        # 0. Deterministic Engineering Graphics numerical solver (takes precedence over LLM math)
        solver_res = solve_eg_problem(clean_q)
        if solver_res.matched:
            return {
                "answer": solver_res.explanation_markdown,
                "status": "ok",
                "source": "deterministic_solver",
                "svg_diagram": solver_res.svg_diagram,
                "solver_results": solver_res.results,
            }

        # 1. Out-of-domain guard (allow both EG theory and AutoCAD procedural queries)
        if not self.is_engineering_graphics_query(clean_q) and not is_autocad_query(clean_q):
            return {
                "answer": NON_EG_RESPONSE,
                "status": "ok",
                "is_out_of_domain": True,
            }

        # 1b. AutoCAD procedural extension routing (kept separate from 141-KU benchmark)
        if is_autocad_query(clean_q):
            matches = retrieve_autocad_procedures(clean_q, top_k=3)
            if matches:
                ctx = format_autocad_context(matches)
                if self.provider_mode == "gemini":
                    try:
                        prompt = (
                            "You are an Engineering Graphics and AutoCAD assistant. "
                            "Answer the user question strictly using the verified AutoCAD procedures below. "
                            "Cite procedure IDs and include command names, step order, units, and common errors.\n\n"
                            f"PROCEDURES:\n{ctx}\n\nQUESTION: {clean_q}"
                        )
                        ans = self.provider.generate(prompt)
                        return {
                            "answer": ans.strip(),
                            "status": "ok",
                            "source": "autocad_extension_rag",
                        }
                    except Exception as err:
                        logger.warning("Gemini failed on AutoCAD query; returning grounded procedure directly: %s", err)
                return {
                    "answer": f"Grounded AutoCAD Procedural Guidance (versioned extension, provider={self.provider_mode}):\n\n{ctx}",
                    "status": "ok",
                    "source": "autocad_extension_direct",
                }

        # 2. Live generation through production RAGGenerator
        try:
            generation = self.generator.generate(clean_q, limit=5)
            answer_text = generation.answer.strip()

            # Check for insufficient knowledge detection in model response
            if (
                not answer_text
                or "available knowledge is insufficient" in answer_text.lower()
                or "no engineering graphics knowledge was retrieved" in answer_text.lower()
            ):
                return {
                    "answer": INSUFFICIENT_KNOWLEDGE_RESPONSE,
                    "status": "ok",
                    "source": "insufficient_knowledge",
                }

            return {
                "answer": answer_text,
                "status": "ok",
                "source": "live_rag",
            }

        except ConfigurationError as err:
            logger.error("Provider configuration error: %s", err)
            return {
                "answer": (
                    "The Engineering Graphics AI service requires a valid Gemini API key to run live generation. "
                    "Please configure EGAI_API_KEY or GEMINI_API_KEY."
                ),
                "status": "configuration_error",
            }

        except (RAGGenerationError, LLMProviderError) as err:
            cause = getattr(err, "__cause__", None) or err
            cause_str = str(cause).lower()
            logger.error("LLM Generation/Provider error: %s (cause: %s)", err, cause)

            if isinstance(cause, ConfigurationError):
                return {
                    "answer": (
                        "The Engineering Graphics AI service requires a valid Gemini API key to run live generation. "
                        "Please configure EGAI_API_KEY or GEMINI_API_KEY."
                    ),
                    "status": "configuration_error",
                }

            if any(k in cause_str for k in ("429", "quota", "rate", "resource_exhausted")):
                return {
                    "answer": (
                        "The Engineering Graphics AI core is currently under high query load (rate limit reached). "
                        "Please try your question again in a few moments."
                    ),
                    "status": "rate_limited",
                }

            return {
                "answer": (
                    "The Engineering Graphics AI service encountered an upstream provider error. "
                    "Please verify provider connectivity and try again."
                ),
                "status": "provider_error",
            }

        except Exception as exc:
            logger.exception("Unexpected error in answer_question: %s", exc)
            return {
                "answer": "An unexpected error occurred while processing your query. Please try again.",
                "status": "error",
            }


# Global service instance
_ai_service: AIService | None = None


def get_ai_service() -> AIService:
    """Get or initialize the global AI service instance."""
    global _ai_service
    if _ai_service is None:
        _ai_service = AIService()
    return _ai_service
