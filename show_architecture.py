#!/usr/bin/env python3
"""
show_architecture.py — Tampilkan arsitektur layer-per-layer (Input -> Output)
dari seluruh model Deep Learning yang digunakan di backend Smart Home Face Recognition.

Model yang diinspeksi sesuai konfigurasi sistem (core/engine.py & api_data/config.json):
  1. YuNet            (face_detection_yunet_2023mar.onnx)          [Deteksi Wajah]
  2. MiniFASNetV2     (fas/models/2.7_80x80_MiniFASNetV2.pth)      [Liveness / Anti-Spoofing 2.7x]
  3. MiniFASNetV1SE   (fas/models/4_0_0_80x80_MiniFASNetV1SE.pth)  [Liveness / Anti-Spoofing 4.0x]
  4. SFace            (models/face_recognition_sface_2021dec.onnx) [Face Embedding - Default]
  5. MobileFaceNet    (MobileFaceNet/weights/mobilefacenet.pt)     [Face Embedding - Fallback/Opsional]

Contoh penggunaan di terminal:
  python show_architecture.py
  python show_architecture.py --model active
  python show_architecture.py --model yunet
  python show_architecture.py --model fas
  python show_architecture.py --model sface
  python show_architecture.py --model mfn
  python show_architecture.py --detail block
  python show_architecture.py --save arsitektur_model.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple


ROOT_DIR = Path(__file__).resolve().parent


def _configure_stdio() -> None:
    """Pastikan output UTF-8 aman di terminal Windows."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


@dataclass
class LayerRow:
    index: str
    name: str
    layer_type: str
    input_shape: str
    output_shape: str
    config: str
    params: int
    is_io: bool = False


# ---------------------------------------------------------------------------
# Helpers umum
# ---------------------------------------------------------------------------

def _fmt_shape(shape: Any) -> str:
    if shape is None:
        return "-"
    if isinstance(shape, (list, tuple)):
        if len(shape) == 0:
            return "[]"
        if isinstance(shape[0], (list, tuple)):
            return " | ".join(_fmt_shape(s) for s in shape)
        return "[" + ", ".join(str(x) for x in shape) + "]"
    return str(shape)


def _extract_tensor_shapes(obj: Any) -> str:
    """Ambil shape dari tensor / tuple / list tensor PyTorch."""
    import torch

    if isinstance(obj, torch.Tensor):
        return _fmt_shape(list(obj.shape))
    if isinstance(obj, (list, tuple)):
        parts = []
        for item in obj:
            if isinstance(item, torch.Tensor):
                parts.append(_fmt_shape(list(item.shape)))
            elif isinstance(item, (list, tuple)):
                sub = _extract_tensor_shapes(item)
                if sub != "-":
                    parts.append(sub)
        return " | ".join(parts) if parts else "-"
    return "-"


def _load_project_config() -> dict:
    cfg_path = ROOT_DIR / "api_data" / "config.json"
    defaults = {
        "yunet_model": "face_detection_yunet_2023mar.onnx",
        "sface_model": "models/face_recognition_sface_2021dec.onnx",
        "fas_model_dir": "fas/models",
        "mfn_repo": "MobileFaceNet",
        "pretrained": "MobileFaceNet/weights/mobilefacenet.pt",
        "model_backend": "sface",
    }
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                defaults.update(data)
        except Exception:
            pass
    return defaults


def _resolve_path(p: str) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return ROOT_DIR / path


def _file_size_mb(path: Path) -> str:
    if not path.exists():
        return "N/A"
    size = path.stat().st_size
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.2f} MB"


def _render_table(rows: List[LayerRow]) -> str:
    headers = ["#", "Layer / Node", "Type", "Input Shape", "Output Shape", "Config / Kernel / Attrs", "Params"]
    matrix = [
        [
            r.index,
            r.name,
            r.layer_type,
            r.input_shape,
            r.output_shape,
            r.config,
            f"{r.params:,}" if r.params > 0 else "0",
        ]
        for r in rows
    ]

    widths = [len(h) for h in headers]
    for row in matrix:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _line(left: str, mid: str, right: str, fill: str = "─") -> str:
        return left + mid.join(fill * (w + 2) for w in widths) + right

    def _fmt_row(vals: List[str], align_right_last: bool = False) -> str:
        cells = []
        for i, v in enumerate(vals):
            if i == 0 or (align_right_last and i == len(vals) - 1):
                cells.append(f" {v:>{widths[i]}} ")
            else:
                cells.append(f" {v:<{widths[i]}} ")
        return "│" + "│".join(cells) + "│"

    out = [
        _line("┌", "┬", "┐"),
        _fmt_row(headers, align_right_last=False),
        _line("├", "┼", "┤"),
    ]
    for idx, row in enumerate(matrix):
        if idx > 0 and rows[idx].is_io and not rows[idx - 1].is_io:
            out.append(_line("├", "┼", "┤", "·"))
        out.append(_fmt_row(row, align_right_last=True))
        if idx == 0 and len(matrix) > 2 and rows[0].is_io and not rows[1].is_io:
            out.append(_line("├", "┼", "┤", "·"))
    out.append(_line("└", "┴", "┘"))
    return "\n".join(out)


def _banner(title: str, subtitle_lines: List[str]) -> str:
    width = max([len(title)] + [len(s) for s in subtitle_lines] + [72])
    border = "=" * (width + 4)
    lines = [border, f"  {title}"]
    for s in subtitle_lines:
        lines.append(f"  {s}")
    lines.append(border)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Inspektor ONNX (YuNet & SFace)
# ---------------------------------------------------------------------------

def _onnx_node_config(node, init_shapes: dict) -> str:
    import onnx

    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    op = node.op_type

    if op == "Conv":
        parts = []
        w_name = node.input[1] if len(node.input) > 1 else ""
        if w_name in init_shapes and len(init_shapes[w_name]) >= 4:
            oc, ic_g, kh, kw = init_shapes[w_name][:4]
            g = attrs.get("group", 1)
            ic = ic_g * g
            parts.append(f"ch={ic}->{oc}")
        if "kernel_shape" in attrs:
            parts.append(f"k={tuple(attrs['kernel_shape'])}")
        if "strides" in attrs:
            parts.append(f"s={tuple(attrs['strides'])}")
        if "pads" in attrs:
            p = attrs["pads"]
            if len(p) == 4 and p[0] == p[2] and p[1] == p[3]:
                parts.append(f"p=({p[0]},{p[1]})")
            else:
                parts.append(f"p={tuple(p)}")
        if attrs.get("group", 1) != 1:
            parts.append(f"g={attrs['group']}")
        if attrs.get("dilations", [1, 1]) != [1, 1]:
            parts.append(f"d={tuple(attrs['dilations'])}")
        return " ".join(parts)

    if op == "MaxPool":
        parts = []
        if "kernel_shape" in attrs:
            parts.append(f"k={tuple(attrs['kernel_shape'])}")
        if "strides" in attrs:
            parts.append(f"s={tuple(attrs['strides'])}")
        if "pads" in attrs:
            p = attrs["pads"]
            parts.append(f"p={tuple(p[:2]) if len(p) == 4 and p[:2] == p[2:] else tuple(p)}")
        return " ".join(parts)

    if op == "BatchNormalization":
        eps = attrs.get("epsilon")
        mom = attrs.get("momentum")
        parts = []
        if eps is not None:
            parts.append(f"eps={eps:.1e}")
        if mom is not None:
            parts.append(f"mom={mom:.2f}")
        return " ".join(parts)

    if op == "Gemm":
        w_name = node.input[1] if len(node.input) > 1 else ""
        parts = []
        if w_name in init_shapes and len(init_shapes[w_name]) == 2:
            r, c = init_shapes[w_name]
            in_f, out_f = (c, r) if attrs.get("transB", 0) else (r, c)
            parts.append(f"in={in_f}->out={out_f}")
        parts.append(f"bias={'yes' if len(node.input) > 2 else 'no'}")
        return " ".join(parts)

    if op == "Dropout":
        ratio = attrs.get("ratio")
        return f"p={ratio:.2f}" if ratio is not None else ""

    if op == "Transpose":
        return f"perm={attrs.get('perm', [])}"

    if op == "Resize":
        mode = attrs.get("mode", b"")
        if isinstance(mode, bytes):
            mode = mode.decode("utf-8", errors="ignore")
        return f"mode={mode}" if mode else ""

    if op == "Flatten":
        return f"axis={attrs.get('axis', 1)}"

    if op == "PRelu":
        s_name = node.input[1] if len(node.input) > 1 else ""
        if s_name in init_shapes:
            return f"slope_shape={tuple(init_shapes[s_name])}"
        return ""

    if op == "Add":
        return "elementwise residual/fpn add"

    if op in ("Sub", "Mul"):
        return "input normalization"

    return ", ".join(f"{k}={v}" for k, v in attrs.items()) if attrs else "-"


def inspect_onnx_model(model_path: Path, title: str, role: str, runtime_note: str = "") -> str:
    if not model_path.exists():
        return f"[SKIP] File model tidak ditemukan: {model_path}\n"

    try:
        import numpy as np
        import onnx
        from onnx import shape_inference
    except ImportError as exc:
        return f"[ERROR] Paket onnx/numpy tidak tersedia ({exc})\n"

    raw_model = onnx.load(str(model_path))
    model = shape_inference.infer_shapes(raw_model)
    graph = model.graph

    init_map = {}
    init_shapes = {}
    for init in graph.initializer:
        dims = list(init.dims)
        numel = int(np.prod(dims)) if dims else 1
        init_map[init.name] = numel
        init_shapes[init.name] = dims

    # Kumpulkan shape seluruh tensor
    tensor_shapes = {}
    for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
        dims = [d.dim_value or d.dim_param or "?" for d in vi.type.tensor_type.shape.dim]
        tensor_shapes[vi.name] = dims

    real_inputs = [inp for inp in graph.input if inp.name not in init_map]
    rows: List[LayerRow] = []

    # Baris Input
    in_desc = ", ".join(inp.name for inp in real_inputs) or "input"
    in_shapes_str = " | ".join(_fmt_shape(tensor_shapes.get(inp.name)) for inp in real_inputs)
    rows.append(LayerRow(
        index="0",
        name=in_desc,
        layer_type="Input",
        input_shape=in_shapes_str,
        output_shape=in_shapes_str,
        config="BGR/RGB tensor input",
        params=0,
        is_io=True,
    ))

    total_node_params = 0
    for idx, node in enumerate(graph.node, start=1):
        data_inputs = [x for x in node.input if x and x not in init_map]
        param_inputs = [x for x in node.input if x and x in init_map]
        node_params = sum(init_map[p] for p in param_inputs)
        total_node_params += node_params

        in_s = " + ".join(_fmt_shape(tensor_shapes.get(x)) for x in data_inputs) if data_inputs else "-"
        out_s = " | ".join(_fmt_shape(tensor_shapes.get(x)) for x in node.output if x)
        cfg = _onnx_node_config(node, init_shapes) or "-"

        rows.append(LayerRow(
            index=str(idx),
            name=node.name or f"{node.op_type}_{idx}",
            layer_type=node.op_type,
            input_shape=in_s,
            output_shape=out_s,
            config=cfg,
            params=node_params,
        ))

    # Baris Output (1 baris per output tensor agar tabel tetap rapi di terminal)
    base_out_idx = len(graph.node) + 1
    if len(graph.output) == 1:
        o = graph.output[0]
        os_str = _fmt_shape(tensor_shapes.get(o.name))
        rows.append(LayerRow(
            index=str(base_out_idx),
            name=o.name,
            layer_type="Output",
            input_shape=os_str,
            output_shape=os_str,
            config="final output tensor",
            params=0,
            is_io=True,
        ))
    else:
        for i, o in enumerate(graph.output):
            os_str = _fmt_shape(tensor_shapes.get(o.name))
            rows.append(LayerRow(
                index=str(base_out_idx + i),
                name=o.name,
                layer_type="Output",
                input_shape=os_str,
                output_shape=os_str,
                config=f"output head {i + 1}/{len(graph.output)}",
                params=0,
                is_io=True,
            ))

    out_summary = (
        _fmt_shape(tensor_shapes.get(graph.output[0].name))
        if len(graph.output) == 1
        else f"{len(graph.output)} heads ({', '.join(f'{o.name}:{_fmt_shape(tensor_shapes.get(o.name))}' for o in graph.output[:3])}, ...)"
    )
    total_init_params = sum(init_map.values())
    subtitles = [
        f"Role          : {role}",
        f"Format / File : ONNX ({model_path.relative_to(ROOT_DIR) if model_path.is_relative_to(ROOT_DIR) else model_path}) [{_file_size_mb(model_path)}]",
        f"Input -> Out  : {in_shapes_str} -> {out_summary}",
        f"Total Nodes   : {len(graph.node)} layer/node | Total Parameter/Initializer: {total_init_params:,} ({total_init_params * 4 / (1024**2):.2f} MB FP32)",
    ]
    if runtime_note:
        subtitles.append(f"Catatan       : {runtime_note}")

    return _banner(title, subtitles) + "\n" + _render_table(rows) + "\n"


# ---------------------------------------------------------------------------
# Inspektor PyTorch (MiniFASNetV2, MiniFASNetV1SE, MobileFaceNet)
# ---------------------------------------------------------------------------

def _pytorch_layer_config(mod) -> str:
    import torch.nn as nn

    if isinstance(mod, nn.Conv2d):
        parts = [f"ch={mod.in_channels}->{mod.out_channels}", f"k={mod.kernel_size}", f"s={mod.stride}"]
        if mod.padding != (0, 0):
            parts.append(f"p={mod.padding}")
        if mod.groups != 1:
            parts.append(f"g={mod.groups}")
        if mod.bias is None:
            parts.append("bias=False")
        return " ".join(parts)
    if isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
        return f"features={mod.num_features} eps={mod.eps:.0e}"
    if isinstance(mod, nn.Linear):
        return f"in={mod.in_features}->out={mod.out_features} bias={mod.bias is not None}"
    if isinstance(mod, nn.PReLU):
        return f"num_parameters={mod.num_parameters}"
    if isinstance(mod, (nn.ReLU, nn.ReLU6)):
        return f"inplace={mod.inplace}"
    if isinstance(mod, nn.Dropout):
        return f"p={mod.p}"
    if isinstance(mod, nn.AdaptiveAvgPool2d):
        return f"output_size={mod.output_size}"
    if isinstance(mod, nn.Sigmoid):
        return "channel attention gate"
    return "-"


def inspect_pytorch_model(
    model,
    input_size: Tuple[int, int, int, int],
    title: str,
    role: str,
    weight_path: Path,
    detail: str = "layer",
    runtime_note: str = "",
) -> str:
    import torch

    model.eval()
    name_by_id = {id(m): n for n, m in model.named_modules()}
    records: List[dict] = []
    hooks = []

    if detail == "block":
        # Hook anak langsung dari top-level model (blok utama)
        target_modules = [(n, m) for n, m in model.named_children()]
        for n, m in target_modules:
            def _make_block_hook(mod_name: str):
                def _hook(mod, inp, out):
                    records.append({
                        "name": mod_name,
                        "type": mod.__class__.__name__,
                        "in_shape": _extract_tensor_shapes(inp),
                        "out_shape": _extract_tensor_shapes(out),
                        "config": f"sublayers={sum(1 for _ in mod.modules()) - 1}",
                        "params": sum(p.numel() for p in mod.parameters()),
                    })
                return _hook
            hooks.append(m.register_forward_hook(_make_block_hook(n)))
    else:
        # Leaf layer per layer + penanda ResidualAdd / SEGate agar alur forward 100% akurat
        for n, m in model.named_modules():
            if len(list(m.children())) == 0:
                def _make_leaf_hook(mod_name: str):
                    def _hook(mod, inp, out):
                        records.append({
                            "name": mod_name,
                            "type": mod.__class__.__name__,
                            "in_shape": _extract_tensor_shapes(inp),
                            "out_shape": _extract_tensor_shapes(out),
                            "config": _pytorch_layer_config(mod),
                            "params": sum(p.numel() for p in mod.parameters()),
                        })
                    return _hook
                hooks.append(m.register_forward_hook(_make_leaf_hook(n)))
            else:
                cls_name = m.__class__.__name__
                if cls_name == "SEModule":
                    def _make_se_hook(mod_name: str):
                        def _hook(mod, inp, out):
                            s = _extract_tensor_shapes(out)
                            ch = out.shape[1] if hasattr(out, "shape") and len(out.shape) >= 2 else "C"
                            records.append({
                                "name": f"{mod_name}.scale",
                                "type": "SEMultiply",
                                "in_shape": f"{s} * [1, {ch}, 1, 1]",
                                "out_shape": s,
                                "config": "channel attention reweight",
                                "params": 0,
                            })
                        return _hook
                    hooks.append(m.register_forward_hook(_make_se_hook(n)))
                elif getattr(m, "residual", False) or getattr(m, "use_res_connect", False):
                    def _make_res_hook(mod_name: str):
                        def _hook(mod, inp, out):
                            s = _extract_tensor_shapes(out)
                            records.append({
                                "name": f"{mod_name}.add",
                                "type": "ResidualAdd",
                                "in_shape": f"{s} + {s}",
                                "out_shape": s,
                                "config": "skip connection add",
                                "params": 0,
                            })
                        return _hook
                    hooks.append(m.register_forward_hook(_make_res_hook(n)))

    dummy = torch.zeros(*input_size)
    with torch.no_grad():
        final_out = model(dummy)

    for h in hooks:
        h.remove()

    final_out_shape = _extract_tensor_shapes(final_out)
    in_shape_str = _fmt_shape(list(input_size))

    # Jika ada operasi functional view/flatten setelah modul terakhir (seperti di MobileFaceNet)
    if records and records[-1]["out_shape"] != final_out_shape:
        records.append({
            "name": "view_flatten",
            "type": "Tensor.view",
            "in_shape": records[-1]["out_shape"],
            "out_shape": final_out_shape,
            "config": "flatten spatial (1x1 -> 128-D)",
            "params": 0,
        })

    rows: List[LayerRow] = [
        LayerRow(
            index="0",
            name="input",
            layer_type="Input",
            input_shape=in_shape_str,
            output_shape=in_shape_str,
            config="input image tensor",
            params=0,
            is_io=True,
        )
    ]
    for idx, rec in enumerate(records, start=1):
        rows.append(LayerRow(
            index=str(idx),
            name=rec["name"],
            layer_type=rec["type"],
            input_shape=rec["in_shape"],
            output_shape=rec["out_shape"],
            config=rec["config"],
            params=rec["params"],
        ))

    rows.append(LayerRow(
        index=str(len(records) + 1),
        name="output",
        layer_type="Output",
        input_shape=final_out_shape,
        output_shape=final_out_shape,
        config="final output tensor",
        params=0,
        is_io=True,
    ))

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rel_w = weight_path.relative_to(ROOT_DIR) if weight_path.is_relative_to(ROOT_DIR) else weight_path

    subtitles = [
        f"Role          : {role}",
        f"Format / File : PyTorch ({rel_w}) [{_file_size_mb(weight_path)}]",
        f"Input -> Out  : {in_shape_str} -> {final_out_shape}",
        f"Total Layers  : {len(records)} ({detail} view) | Total Params: {total_params:,} (Trainable: {trainable_params:,}, ~{total_params * 4 / (1024**2):.2f} MB FP32)",
    ]
    if runtime_note:
        subtitles.append(f"Catatan       : {runtime_note}")

    return _banner(title, subtitles) + "\n" + _render_table(rows) + "\n"


# ---------------------------------------------------------------------------
# Builder tiap model di project
# ---------------------------------------------------------------------------

def show_yunet(cfg: dict) -> str:
    p = _resolve_path(cfg["yunet_model"])
    return inspect_onnx_model(
        model_path=p,
        title="MODEL 1: YuNet (Face Detection)",
        role="Mendeteksi bounding box wajah + 5 titik landmark (mata kanan/kiri, hidung, sudut mulut)",
        runtime_note="Static graph ONNX [1, 3, 640, 640]; saat runtime OpenCV memanggil setInputSize(w, h) sesuai ukuran frame.",
    )


def show_minifasnet(cfg: dict, detail: str, variant: str = "both") -> List[str]:
    outputs = []
    fas_dir = _resolve_path(cfg["fas_model_dir"])
    try:
        from fas.predictor import _get_kernel, _parse_model_name, MODEL_DICT
        import torch
    except Exception as exc:
        return [f"[ERROR] Gagal mengimpor modul MiniFASNet: {exc}\n"]

    pth_files = sorted(fas_dir.glob("*.pth")) if fas_dir.exists() else []
    if not pth_files:
        return [f"[SKIP] Tidak ada file .pth di {fas_dir}\n"]

    for pth in pth_files:
        h, w, model_type, scale = _parse_model_name(pth.name)
        if variant == "v2" and model_type != "MiniFASNetV2":
            continue
        if variant == "v1se" and model_type != "MiniFASNetV1SE":
            continue

        kernel = _get_kernel(h, w)
        model_cls = MODEL_DICT.get(model_type)
        if model_cls is None:
            continue
        net = model_cls(conv6_kernel=kernel)
        try:
            state_dict = torch.load(str(pth), map_location="cpu", weights_only=True)
            clean_state = {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in state_dict.items()
            }
            net.load_state_dict(clean_state)
        except Exception as exc:
            outputs.append(f"[WARN] Bobot {pth.name} gagal dimuat ({exc}), memakai arsitektur default.\n")

        label_idx = "2A" if model_type == "MiniFASNetV2" else "2B"
        outputs.append(inspect_pytorch_model(
            model=net,
            input_size=(1, 3, h, w),
            title=f"MODEL {label_idx}: {model_type} (Face Anti-Spoofing / Liveness, Scale {scale}x)",
            role=f"Klasifikasi liveness wajah 3 kelas [0=Fake/Print, 1=Real, 2=Fake/Replay] pada crop skala {scale}x",
            weight_path=pth,
            detail=detail,
            runtime_note="Input BGR float [0..255] tanpa /255; skor akhir adalah rata-rata Softmax ensemble V2 + V1SE.",
        ))
    return outputs


def show_sface(cfg: dict, is_active: bool) -> str:
    p = _resolve_path(cfg["sface_model"])
    status_tag = "DEFAULT AKTIF" if is_active else "OPSIONAL"
    return inspect_onnx_model(
        model_path=p,
        title=f"MODEL 3: SFace ({status_tag} — Face Recognition / Embedding)",
        role="Ekstraksi vektor fitur wajah 128-D (dilanjutkan L2-normalisasi & Cosine Similarity)",
        runtime_note="Input crop aligned 112x112 BGR dari OpenCV FaceRecognizerSF.alignCrop().",
    )


def show_mobilefacenet(cfg: dict, detail: str, is_active: bool) -> str:
    mfn_repo = _resolve_path(cfg["mfn_repo"])
    pretrained = _resolve_path(cfg["pretrained"])
    if not mfn_repo.exists():
        return f"[SKIP] Folder MobileFaceNet tidak ditemukan: {mfn_repo}\n"

    try:
        import torch
        if str(mfn_repo) not in sys.path:
            sys.path.insert(0, str(mfn_repo))
        from mobilefacenet import MobileFaceNet

        net = MobileFaceNet()
        if pretrained.exists():
            state = torch.load(str(pretrained), map_location="cpu", weights_only=True)
            net.load_state_dict(state, strict=False)
    except Exception as exc:
        return f"[ERROR] Gagal memuat MobileFaceNet: {exc}\n"

    status_tag = "AKTIF" if is_active else "FALLBACK / OPSIONAL"
    return inspect_pytorch_model(
        model=net,
        input_size=(1, 3, 112, 112),
        title=f"MODEL 4: MobileFaceNet ({status_tag} — Face Recognition / Embedding)",
        role="Ekstraksi vektor embedding wajah 128-D (digunakan jika --model-backend mobilefacenet atau SFace gagal)",
        weight_path=pretrained,
        detail=detail,
        runtime_note="Input RGB 112x112 ternormalisasi [-1, 1], output 128-D di-L2-normalize untuk Cosine Similarity.",
    )


def build_pipeline_overview(cfg: dict) -> str:
    backend = (cfg.get("model_backend") or "sface").lower()
    active_rec = "SFace (face_recognition_sface_2021dec.onnx)" if backend == "sface" else "MobileFaceNet (mobilefacenet.pt)"
    lines = [
        "╔══════════════════════════════════════════════════════════════════════════════╗",
        "║         ARSITEKTUR MODEL DEEP LEARNING — SMART HOME FACE RECOGNITION         ║",
        "╚══════════════════════════════════════════════════════════════════════════════╝",
        f"  Backend Recognition Aktif (api_data/config.json) : {active_rec}",
        "  Alur Pipeline AI (core/ai/pipeline.py):",
        "    Frame BGR",
        "      └─▶ [1] YuNet (ONNX)              : Input [1,3,H,W] -> BBox + 5 Landmarks",
        "      └─▶ [2] MiniFASNet Ensemble (PTH) : Input [1,3,80,80] (2.7x V2 + 4.0x V1SE) -> Prob [1,3] (Real/Spoof)",
        f"      └─▶ [3] {active_rec:<26}: Input [1,3,112,112] -> Embedding [1,128] -> Cosine Similarity",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Tampilkan arsitektur layer-per-layer (Input -> Output) model yang digunakan di backend."
    )
    ap.add_argument(
        "--model",
        default="all",
        choices=["all", "active", "yunet", "fas", "minifasnet", "minifasnetv2", "minifasnetv1se", "sface", "mfn", "mobilefacenet"],
        help="Pilih model yang ditampilkan (default: all).",
    )
    ap.add_argument(
        "--detail",
        default="layer",
        choices=["layer", "block"],
        help="Tingkat detail untuk model PyTorch: 'layer' (setiap layer dari input ke output) atau 'block' (per blok).",
    )
    ap.add_argument(
        "--save",
        default="",
        help="Opsional: simpan hasil output ke file teks (misal: --save architecture.txt).",
    )
    return ap.parse_args()


def main() -> None:
    _configure_stdio()
    args = parse_args()
    cfg = _load_project_config()
    backend = (cfg.get("model_backend") or "sface").lower()

    sections: List[str] = [build_pipeline_overview(cfg)]
    choice = args.model.lower()

    if choice in ("all", "active", "yunet"):
        sections.append(show_yunet(cfg))

    if choice in ("all", "active", "fas", "minifasnet"):
        sections.extend(show_minifasnet(cfg, detail=args.detail, variant="both"))
    elif choice == "minifasnetv2":
        sections.extend(show_minifasnet(cfg, detail=args.detail, variant="v2"))
    elif choice == "minifasnetv1se":
        sections.extend(show_minifasnet(cfg, detail=args.detail, variant="v1se"))

    if choice in ("all", "sface") or (choice == "active" and backend == "sface"):
        sections.append(show_sface(cfg, is_active=(backend == "sface")))

    if choice in ("all", "mfn", "mobilefacenet") or (choice == "active" and backend == "mobilefacenet"):
        sections.append(show_mobilefacenet(cfg, detail=args.detail, is_active=(backend == "mobilefacenet")))

    report = "\n".join(sections)
    print(report)

    if args.save:
        out_path = Path(args.save)
        out_path.write_text(report, encoding="utf-8")
        print(f"[OK] Output disimpan ke: {out_path.resolve()}")


if __name__ == "__main__":
    main()
