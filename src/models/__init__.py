"""Model registry. Every model follows the shared format:
forward(x [B,1024,6]) -> (x_hat [B,1024,6], logits [B,1024,2] or None).
To add a model (e.g. Selima's CNN or BiGRU), import its class here and add it to MODELS.
"""
from .transformer import TransformerDenoiser
from .baselines import BiGRUDenoiser, CNNAE

MODELS = {
    "transformer": TransformerDenoiser,
    "cnn_ae": CNNAE,
    "CNNAE": CNNAE,
    "bigru": BiGRUDenoiser,
    "BiGRUDenoiser": BiGRUDenoiser,
}


def build_model(name, **kwargs):
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    return MODELS[name](**kwargs)
