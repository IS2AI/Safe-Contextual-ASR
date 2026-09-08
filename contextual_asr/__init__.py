"""Context-robust biasing for speech LLMs.

Stages: acoustic entity retrieval over a TTS-rendered catalog (``catalog``, ``retriever``,
``search``), optional knowledge-graph coherence reranking (``rerank``, ``graph``), prompt
construction (``prompt``), decoding with a rank-16 adapter per backbone (``decode``), and
official scoring (``score``).
"""

__version__ = "0.1.0"
