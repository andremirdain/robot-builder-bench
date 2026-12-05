"""One adapter per way of reaching a model behind an API.

    base.py                 what a back end looks like to a loop: ``start`` and ``send``
    openrouter_backend.py   OpenRouter's Chat Completions API, key from OPENROUTER_API_KEY,
                            upstream pinned to the model's own lab, fallbacks off

``model_runner.vision_api`` is the loop that uses them. A model that is driven as an agent session
needs no back end: it calls the experiment's own command (``model_runner.vision_loop``).
"""
