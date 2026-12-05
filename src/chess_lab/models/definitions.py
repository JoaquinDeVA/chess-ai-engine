"""The trained model as the laboratory defines it: weights and saved file.

The model is the network that plays, and a variant with a hidden head per output bucket. The
laboratory trains them and saves each as the
JSON file that the UCI binary reads (``schema``, ``features``, ``rep`` and ``layers``), in
:data:`chess_lab.models.store.loader.ARTIFACTS_DIR`; the core checks its shapes
(:meth:`NeuralEvalModel.evaluator`).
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
    pieces (``(pieces - 1) * buckets // 32``). With a head, each bucket first has its own hidden
    layer of ``head`` units over the accumulators, clipped to ``[0, 1]``, and its unit reads it.

    :param layers: ``(weights, bias)`` of the accumulator and of the output layers.
    :param rep: Representation of the training target as a plain dictionary, saved untouched.
    :cvar name: Model name, also used for the artifact and card file names.
    :cvar feature_set: Name of the inputs, saved in the file and part of the cache key.
    :cvar architecture: One-line description of the architecture, for the model card.
    :cvar width: Accumulator width of a new network, a multiple of ``_core.WIDTH_MULTIPLE``; a
        loaded network has the width of its file.
    :cvar output_buckets: Units of the output of a new network, from 1 to
        ``_core.MAX_OUTPUT_BUCKETS``; a loaded network has those of its file.
    :cvar head: Hidden units of each bucket; 0 for a linear output.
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
    head: ClassVar[int] = 0

    @classmethod
    def layer_shapes(cls) -> List[Tuple[int, int]]:
        """``(fan_in, fan_out)`` of the weight layers of a new network, accumulator first.

        :return: The accumulator and the output layer; the output reads the accumulators of both
            sides (the mover's, then the rival's, over the same first-layer weights), so it has
            twice the inputs. With a head the output is two layers: the hidden units of every
            bucket, ``(2 * width, output_buckets * head)``, bucket ``b`` in columns ``b * head``
            to ``(b + 1) * head - 1``; and ``(head, output_buckets)``, whose column ``b`` reads
            the hidden units of bucket ``b``.
        """
        if not cls.head:
            return [(_core.INPUTS, cls.width), (2 * cls.width, cls.output_buckets)]
        return [
            (_core.INPUTS, cls.width),
            (2 * cls.width, cls.output_buckets * cls.head),
            (cls.head, cls.output_buckets),
        ]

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
        return _core.Evaluator.network(*layers)

    @classmethod
    def load(cls, path: Path) -> "NeuralEvalModel":
        """Load a saved network; its width and output buckets are those of the file.

        The core checks the file as the UCI binary does (schema, inputs, shapes).

        :param path: File to load.
        :return: The model, with the representation it was trained with.
        :raises FileNotFoundError: If the file does not exist.
        :raises ValueError: If the core rejects the file.
        """
        text = Path(path).read_text(encoding="utf-8")
        _core.Evaluator.from_json(text)
        data = json.loads(text)
        layers = [
            (np.reshape(layer["weights"], (layer["fan_in"], layer["fan_out"])), layer["bias"])
            for layer in data["layers"]
        ]
        return cls(layers=layers, rep=data.get("rep"))

    def save(self, path: Path) -> Path:
        """Save the file that the core and :meth:`load` read.

        :param path: Destination.
        :return: The path that was written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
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
        with atomic_path(path) as temporary:
            temporary.write_text(json.dumps(data), encoding="utf-8")
        return path


class HeadModel(NeuralEvalModel):
    """The network that plays with a hidden layer of 16 units in every bucket."""

    name = "net_pst_threats_w128_ob8h16_both"
    architecture = (
        "Sparse network: 768 slotted piece-square inputs seen from both sides plus 5 threat "
        "inputs of the mover, one shared 128 accumulator, 256-16-1 in each of 8 buckets of 4 "
        "piece counts (3 layers)"
    )
    head = 16


#: The models of the laboratory by name.
MODELS: Dict[str, Type[NeuralEvalModel]] = {cls.name: cls for cls in (NeuralEvalModel, HeadModel)}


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
    :return: The loaded model.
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
