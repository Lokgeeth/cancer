"""Part 1: Baseline architecture — matrix dimensions & trainable parameter count."""
from models import BaselineFFNN, count_parameters, layer_shapes_report

LAYER_DIMS = [
    ("fc1 (Input -> Hidden1)", "W1: (10, 20)", "b1: (10,)", 20 * 10 + 10),
    ("fc2 (Hidden1 -> Hidden2)", "W2: (10, 10)", "b2: (10,)", 10 * 10 + 10),
    ("fc3 (Hidden2 -> Hidden3)", "W3: (10, 10)", "b3: (10,)", 10 * 10 + 10),
    ("fc4 (Hidden3 -> Hidden4)", "W4: (10, 10)", "b4: (10,)", 10 * 10 + 10),
    ("fc5 (Hidden4 -> Hidden5)", "W5: (10, 10)", "b5: (10,)", 10 * 10 + 10),
    ("fc6 (Hidden5 -> Output)", "W6: (1, 10)", "b6: (1,)", 1 * 10 + 1),
]


def report() -> str:
    lines = ["Part 1: Baseline FFNN — layer-by-layer matrix dimensions", "=" * 60]
    total = 0
    for name, w, b, n in LAYER_DIMS:
        lines.append(f"{name:28s} {w:14s} {b:10s} -> {n} params")
        total += n
    lines.append("-" * 60)
    lines.append(f"Hand-computed total trainable parameters: {total}")
    lines.append("")
    lines.append("Verification via model.named_parameters():")
    lines.append(layer_shapes_report(BaselineFFNN()))
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
