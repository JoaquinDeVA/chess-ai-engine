"""The trained model as the laboratory defines it: weights and saved file.

The model is the network that plays: its two layers. The laboratory trains it, saves it as a
``.npz`` file in :data:`chess_lab.models.store.loader.ARTIFACTS_DIR` and reads it back here, the
only reader of that format; :meth:`NeuralEvalModel.evaluator` hands it to the core.
"""

import json
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np

from chess_engine import _core
from chess_lab.atomic import atomic_path

from .store.loader import artifact_path, split_spec

Layer = Tuple[np.ndarray, np.ndarray]


#: Most units of the output layer: one per piece count (the core has the same bound).
MAX_OUTPUT_BUCKETS = 32


class NeuralEvalModel:
    """The network over the sparse inputs, saved in one ``.npz`` file.

    The accumulator over the piece and threat inputs, then one linear layer over the accumulators
    of both sides, whose value is the logit of the expected score of the player to move. With
    several output buckets, the position reads one unit of the output, chosen by its number of
    pieces (``(pieces - 1) * buckets // 32``).

    :param layers: ``(weights, bias)`` of the accumulator and of the output.
    :param rep: Representation of the training target as a plain dictionary, saved untouched.
    :cvar name: Model name, also used for the artifact and card file names.
    :cvar feature_set: Name of the inputs, saved in the file and part of the cache key.
    :cvar architecture: One-line description of the architecture, for the model card.
    :cvar width: Accumulator width of a new network, a multiple of 8 (the core reads it eight
        values at a time); a loaded network has the width of its file.
    :cvar output_buckets: Units of the output of a new network, from 1 to
        :data:`MAX_OUTPUT_BUCKETS`; a loaded network has those of its file.
    """

    name: ClassVar[str] = "net_pst_threats_w128_ob8_both"
    feature_set: ClassVar[str] = "pst_threats"
    architecture: ClassVar[str] = (
        "Sparse network: 768 slotted piece-square inputs seen from both sides plus 5 threat "
        "inputs of the mover, one shared 128 accumulator, 256-8 with one output unit per 4 "
        "piece counts (2 layers)"
    )
    width: ClassVar[int] = 128
    output_buckets: ClassVar[int] = 8

    @classmethod
    def layer_shapes(cls) -> List[Tuple[int, int]]:
        """``(fan_in, fan_out)`` of the weight layers of a new network, accumulator first.

        :return: The accumulator and the output layer; the output reads the accumulators of both
            sides (the mover's, then the rival's, over the same first-layer weights), so it has
            twice the inputs.
        """
        from .features import FEATURE_SETS

        rows = FEATURE_SETS[cls.feature_set].size()
        return [(rows, cls.width), (2 * cls.width, cls.output_buckets)]

    def __init__(self, layers: Sequence[Layer], rep: Optional[Dict[str, Any]] = None):
        self.rep: Dict[str, Any] = dict(rep) if rep else {}
        self.layers: List[Layer] = [
            (np.asarray(weights, dtype=np.float64), np.asarray(bias, dtype=np.float64))
            for weights, bias in layers
        ]

    @classmethod
    def default_path(cls) -> Path:
        """Location of the default saved model of this class.

        :return: ``ARTIFACTS_DIR/<name>.npz``.
        """
        return artifact_path(cls.name)

    def count_parameters(self) -> int:
        """Weights and biases of all layers.

        :return: Total number of parameters.
        """
        return sum(weights.size + bias.size for weights, bias in self.layers)

    def evaluator(self) -> "_core.Evaluator":
        """The model as an evaluation of the core.

        :return: Evaluator that runs inside the core.
        :raises ValueError: If the core rejects the shapes of the layers.
        """
        layers = [
            (np.ascontiguousarray(weights), np.ascontiguousarray(bias))
            for weights, bias in self.layers
        ]
        return _core.Evaluator.network(*layers)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "NeuralEvalModel":
        """Load a saved network; its width and output buckets are those of the file.

        The size of the input layer is not checked here: the core rejects a mismatch when it
        builds the evaluation.

        :param path: File to load; defaults to :meth:`default_path`.
        :return: The model, with the representation it was trained with.
        :raises FileNotFoundError: If the file does not exist.
        :raises ValueError: If the file holds another network: other inputs, more layers, or
            shapes that do not fit.
        """
        path = Path(path) if path else cls.default_path()
        if not path.exists():
            raise FileNotFoundError(f"model file not found: {path}")
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            if meta["features"] != cls.feature_set:
                raise ValueError(f"{path} was saved with features {meta['features']!r}")
            count = sum(name.startswith("W") for name in data.files)
            if count != 2:
                raise ValueError(f"{path} has {count} layers, expected 2")
            layers = [(data[f"W{i}"], data[f"b{i}"]) for i in range(2)]
        (table, bias), (output, output_bias) = layers
        width, buckets = bias.size, output_bias.size
        if (
            width % 8
            or not 1 <= buckets <= MAX_OUTPUT_BUCKETS
            or table.shape[1:] != (width,)
            or output.shape != (2 * width, buckets)
        ):
            raise ValueError(
                f"{path}: the layers have shapes {table.shape} and {output.shape}, which are "
                "not an accumulator of a multiple of 8 and an output over both sides"
            )
        return cls(layers=layers, rep=meta["rep"])

    def save(self, path: Optional[Path] = None) -> Path:
        """Save the layers, the inputs, the accumulator width and the representation.

        :param path: Destination; defaults to :meth:`default_path`.
        :return: The path that was written.
        """
        path = Path(path) if path else self.default_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, np.ndarray] = {}
        for position, (weights, bias) in enumerate(self.layers):
            arrays[f"W{position}"], arrays[f"b{position}"] = weights, bias
        meta = {
            "features": self.feature_set,
            "rep": self.rep,
            "hidden": [self.layers[0][1].size],
            "families": [],
        }
        # A file object keeps numpy from appending ".npz" to the requested name.
        with atomic_path(path) as temporary, open(temporary, "wb") as handle:
            np.savez(handle, meta=np.array(json.dumps(meta)), **arrays)
        return path


#: The models of the project by name.
MODELS: Dict[str, Type[NeuralEvalModel]] = {NeuralEvalModel.name: NeuralEvalModel}


def available_models() -> List[str]:
    """Names of the models the laboratory defines.

    :return: Sorted list of names.
    """
    return sorted(MODELS)


def get_model_class(name: str) -> Type[NeuralEvalModel]:
    """Look a model class up by name.

    :param name: Model name.
    :return: The model class.
    :raises KeyError: With the list of valid names if ``name`` is unknown.
    """
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(
            f"unknown model {name!r}; available: {', '.join(available_models())}"
        ) from None


def load_model(spec: str, path: Optional[Path] = None) -> NeuralEvalModel:
    """Load the saved model named by ``spec``.

    :param spec: Model name, or ``name@tag`` for a tagged artifact.
    :param path: Saved file; defaults to :func:`chess_lab.models.store.loader.artifact_path`.
    :return: The loaded model.
    :raises KeyError: If the name is unknown.
    :raises FileNotFoundError: If the model file does not exist (train it first).
    """
    name, _ = split_spec(spec)
    return get_model_class(name).load(path or artifact_path(spec))


def load_evaluator(spec: str, path: Optional[Path] = None) -> "_core.Evaluator":
    """The core evaluation of the saved model named by ``spec``.

    :param spec: Model name, or ``name@tag`` for a tagged artifact.
    :param path: Saved file; defaults to :func:`chess_lab.models.store.loader.artifact_path`.
    :return: Evaluator that runs inside the core.
    :raises KeyError: If the name is unknown.
    :raises FileNotFoundError: If the model file does not exist (train it first).
    :raises ValueError: If the weights do not fit the network.
    """
    return load_model(spec, path).evaluator()
