"""The trained model as the laboratory defines it: weights and saved file.

A model is a network of two layers: :class:`NeuralEvalModel` is the one that plays and
:class:`KingPawnZoneModel` reads other inputs (:data:`MODELS` lists them by name). The laboratory
trains it and saves it as the JSON file that the UCI binary reads (``schema``, ``features``,
``rep`` and ``layers``), in :data:`chess_lab.models.store.loader.ARTIFACTS_DIR`; the core checks
its shapes (:meth:`NeuralEvalModel.evaluator`).
"""

import json
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np

from chess_engine import _core
from chess_lab.atomic import atomic_path

from .store.loader import artifact_path, split_spec

Layer = Tuple[np.ndarray, np.ndarray]


class NeuralEvalModel:
    """The network over the sparse inputs, saved in one JSON file.

    The accumulator over the piece and threat inputs, then one linear layer over the accumulators
    of both sides, whose value is the logit of the expected score of the player to move. With
    several output buckets, the position reads one unit of the output, chosen by its number of
    pieces (``(pieces - 1) * buckets // 32``).

    :param layers: ``(weights, bias)`` of the accumulator and of the output.
    :param rep: Representation of the training target as a plain dictionary, saved untouched.
    :cvar name: Model name, also used for the artifact and card file names.
    :cvar feature_set: Name of the inputs (a key of ``_core.FEATURE_SETS``), saved in the file and
        part of the cache key.
    :cvar architecture: One-line description of the architecture, for the model card.
    :cvar width: Accumulator width of a new network, a multiple of ``_core.WIDTH_MULTIPLE``; a
        loaded network has the width of its file.
    :cvar output_buckets: Units of the output of a new network, from 1 to
        ``_core.MAX_OUTPUT_BUCKETS``; a loaded network has those of its file.
    """

    name: ClassVar[str] = "net_pst_threats_w128_ob8_both"
    feature_set: ClassVar[str] = _core.FEATURES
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
        inputs = _core.FEATURE_SETS[cls.feature_set]["inputs"]
        return [(inputs, cls.width), (2 * cls.width, cls.output_buckets)]

    def __init__(self, layers: Sequence[Layer], rep: Optional[Dict[str, Any]] = None):
        self.rep: Dict[str, Any] = dict(rep) if rep else {}
        self.layers: List[Layer] = [
            (np.asarray(weights, dtype=np.float64), np.asarray(bias, dtype=np.float64))
            for weights, bias in layers
        ]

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
        return _core.Evaluator.network(*layers, self.feature_set)

    @classmethod
    def load(cls, path: Path) -> "NeuralEvalModel":
        """Load a saved network; its width and output buckets are those of the file.

        The core checks the file as the UCI binary does (schema, inputs, shapes).

        :param path: File to load.
        :return: The model, with the representation it was trained with.
        :raises FileNotFoundError: If the file does not exist.
        :raises ValueError: If the core rejects the file, or its ``features`` are not those of
            this class.
        """
        text = Path(path).read_text(encoding="utf-8")
        _core.Evaluator.from_json(text)
        data = json.loads(text)
        if not isinstance(data.get("rep", {}), dict):
            raise ValueError(f"{path}: 'rep' must be an object, got {type(data['rep']).__name__}")
        if data["features"] != cls.feature_set:
            raise ValueError(
                f"{path} has the inputs {data['features']!r}, but {cls.name} reads "
                f"{cls.feature_set!r}"
            )
        layers = [
            (np.reshape(layer["weights"], (layer["fan_in"], layer["fan_out"])), layer["bias"])
            for layer in data["layers"]
        ]
        return cls(layers=layers, rep=data.get("rep"))

    def save(self, path: Path) -> Path:
        """Save the file that the core and :meth:`load` read.

        :param path: Destination.
        :return: The path that was written.
        :raises ValueError: If the weights are not finite or the core rejects the shapes; the
            previous file, if any, is left untouched.
        """
        path = Path(path)
        data = {
            "schema": _core.MODEL_SCHEMA,
            "features": self.feature_set,
            "rep": self.rep,
            "layers": [
                {
                    "fan_in": weights.shape[0],
                    "fan_out": weights.shape[1],
                    "weights": weights.ravel().tolist(),
                    "bias": bias.tolist(),
                }
                for weights, bias in self.layers
            ],
        }
        text = json.dumps(data, allow_nan=False)
        self.evaluator()
        with atomic_path(path) as temporary:
            temporary.write_text(text, encoding="utf-8")
        return path


class KingPawnZoneModel(NeuralEvalModel):
    """The network over the inputs of ``pst_threats_kpz``; it does not play yet."""

    name = "net_pst_threats_kpz_w128_ob8_both"
    feature_set = "pst_threats_kpz"
    architecture = (
        "Sparse network: 4 blocks of 768 slotted piece-square inputs (one per king block of "
        "the view) seen from both sides, 384 pawn-structure inputs (passed, isolated and "
        "doubled) and 7 dense inputs of the mover (5 threats and 2 of the king zone), one "
        "shared 128 accumulator, 256-8 with one output unit per 4 piece counts (2 layers)"
    )


#: The models of the laboratory by name.
MODELS: Dict[str, Type[NeuralEvalModel]] = {
    cls.name: cls for cls in (NeuralEvalModel, KingPawnZoneModel)
}


def model_class(name: str) -> Type[NeuralEvalModel]:
    """The model class named ``name``.

    :param name: Model name (without tag).
    :return: The class.
    :raises KeyError: With the valid names, if ``name`` is not one.
    """
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; available: {', '.join(MODELS)}") from None


def load_model(spec: str, path: Optional[Path] = None) -> NeuralEvalModel:
    """Load the saved model named by ``spec``.

    :param spec: Model name, or ``name@tag`` for a tagged artifact.
    :param path: Saved file; defaults to :func:`chess_lab.models.store.loader.artifact_path`.
    :return: The loaded model, of the class of its name.
    :raises KeyError: If the name is not a model of the laboratory.
    :raises FileNotFoundError: If the model file does not exist (train it first).
    """
    return model_class(split_spec(spec)[0]).load(path or artifact_path(spec))


def load_evaluator(spec: str, path: Optional[Path] = None) -> "_core.Evaluator":
    """The core evaluation of the saved model named by ``spec``.

    :param spec: Model name, or ``name@tag`` for a tagged artifact.
    :param path: Saved file; defaults to :func:`chess_lab.models.store.loader.artifact_path`.
    :return: Evaluator that runs inside the core.
    :raises FileNotFoundError: If the model file does not exist (train it first).
    """
    return _core.Evaluator.from_json(Path(path or artifact_path(spec)).read_text(encoding="utf-8"))
