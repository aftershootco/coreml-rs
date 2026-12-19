"""Regenerate affine.mlmodel with coremltools 9.0 (not needed to run tests).

Synthetic model, no trained/proprietary weights: x:[4] -> y=2*x+1, z=-x.
"""
from pathlib import Path

from coremltools.proto import FeatureTypes_pb2, Model_pb2

model = Model_pb2.Model()
model.specificationVersion = 4
model.description.metadata.shortDescription = "Synthetic deterministic affine test fixture"
for collection, names in ((model.description.input, ["x"]),
                          (model.description.output, ["y", "z"])):
    for name in names:
        feature = collection.add()
        feature.name = name
        feature.type.multiArrayType.shape.append(4)
        feature.type.multiArrayType.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT32
model.neuralNetwork.arrayInputShapeMapping = 1  # EXACT_ARRAY_MAPPING
for name, alpha, beta in (("y", 2.0, 1.0), ("z", -1.0, 0.0)):
    layer = model.neuralNetwork.layers.add()
    layer.name = name
    layer.input.append("x")
    layer.output.append(name)
    layer.activation.linear.alpha = alpha
    layer.activation.linear.beta = beta

Path(__file__).with_name("affine.mlmodel").write_bytes(
    model.SerializeToString(deterministic=True)
)
