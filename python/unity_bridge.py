"""Bridge between the Unity network format (TestNetwork.json) and the PyTorch MLP.

Unity stores each layer's weights as a flat array indexed
    weights[nodeOut * numNodesIn + nodeIn]
which is exactly the row-major layout of nn.Linear.weight (shape [out, in]),
so the arrays map across directly with a reshape.
"""
import json
import torch

from models import MLP

# Unity ActivationType enum -> name (see Activation.cs)
_ACTIVATION_NAMES = {0: "Sigmoid", 1: "TanH", 2: "ReLU", 3: "SiLU", 4: "Softmax"}


def load_unity_json(path):
    """Load a Unity-saved network into a PyTorch MLP. Returns (model, info)."""
    with open(path, "r") as f:
        data = json.load(f)

    layer_sizes = data["layerSizes"]
    model = MLP(tuple(layer_sizes))

    linear_layers = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    assert len(linear_layers) == len(data["connections"]), "layer count mismatch"

    with torch.no_grad():
        for layer, conn in zip(linear_layers, data["connections"]):
            n_out, n_in = layer.weight.shape
            w = torch.tensor(conn["weights"], dtype=torch.float32).reshape(n_out, n_in)
            b = torch.tensor(conn["biases"], dtype=torch.float32)
            layer.weight.copy_(w)
            layer.bias.copy_(b)

    info = {
        "layer_sizes": layer_sizes,
        "activations": [_ACTIVATION_NAMES.get(c["activationType"], "?") for c in data["connections"]],
    }
    return model, info


def save_unity_json(model, path, cost_function_type=1):
    """Export a PyTorch MLP back into the Unity JSON format.

    cost_function_type: 0 = MeanSquaredError, 1 = CrossEntropy (Unity enum).
    Output activation is written as Softmax (4), hidden layers as ReLU (2),
    matching the Unity CIFAR config.
    """
    linear_layers = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    layer_sizes = [linear_layers[0].in_features] + [l.out_features for l in linear_layers]

    connections = []
    for i, layer in enumerate(linear_layers):
        is_output = i == len(linear_layers) - 1
        connections.append({
            "weights": layer.weight.detach().cpu().flatten().tolist(),
            "biases": layer.bias.detach().cpu().tolist(),
            "activationType": 4 if is_output else 2,  # Softmax / ReLU
        })

    data = {
        "layerSizes": layer_sizes,
        "connections": connections,
        "costFunctionType": cost_function_type,
    }
    with open(path, "w") as f:
        json.dump(data, f)
