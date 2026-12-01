"""
testing/buat_diagram_minifasnet.py
==================================
Menghasilkan diagram arsitektur 2-cabang (MiniFASNetV2 skala 2.7x vs MiniFASNetV1SE skala 4.0x)
sesuai implementasi aktual pada fas/minifasnet.py dan fas/predictor.py.

Output:
  - testing/arsitektur_minifasnet_2cabang.png (300 DPI)
  - testing/arsitektur_minifasnet_2cabang.svg (vektor)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


OUT_DIR = Path(__file__).resolve().parent


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#102A43",
    body_color: str = "#243B53",
    lw: float = 1.3,
    title_size: float = 8.3,
    body_size: float = 6.7,
    rounding: float = 0.010,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)

    ax.text(
        x + w / 2,
        y + h * 0.76,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.35,
        body,
        ha="center",
        va="center",
        fontsize=body_size,
        color=body_color,
        linespacing=1.28,
        zorder=4,
    )


def draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#2B5B84", lw: float = 1.5):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.38,head_width=0.22",
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=5,
    )


def build_diagram():
    fig, ax = plt.subplots(figsize=(21, 9.2), dpi=300)
    fig.patch.set_facecolor("#F4F8FB")
    ax.set_facecolor("#F4F8FB")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ------------------------------------------------------------------
    # 1. Header Banner
    # ------------------------------------------------------------------
    header_box = FancyBboxPatch(
        (0.018, 0.892),
        0.964,
        0.088,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor="#FFF8E7",
        edgecolor="#C88A1E",
        linewidth=1.6,
        zorder=2,
    )
    ax.add_patch(header_box)
    ax.text(
        0.50,
        0.950,
        "Arsitektur Ensemble Anti-Spoofing: MiniFASNetV2 (Skala 2,7) vs MiniFASNetV1SE (Skala 4,0)",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#332200",
        zorder=3,
    )
    ax.text(
        0.50,
        0.913,
        "Input dari YuNet (Frame BGR + BBox)  →  FaceCropper menghasilkan 2 crop wajah 80×80×3 (BGR float [0..255]) untuk masing-masing cabang",
        ha="center",
        va="center",
        fontsize=9.4,
        color="#5C4410",
        zorder=3,
    )

    # ------------------------------------------------------------------
    # 2. Container Cabang 1 (MiniFASNetV2) & Cabang 2 (MiniFASNetV1SE)
    #    Sisakan ruang kanan (x = 0.956..0.985) untuk routing panah V2 ke Ensemble
    # ------------------------------------------------------------------
    cont_x = 0.018
    cont_w = 0.936

    c_v2 = FancyBboxPatch(
        (cont_x, 0.545),
        cont_w,
        0.322,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor="#FFFFFF",
        edgecolor="#8FB3D9",
        linewidth=1.4,
        zorder=1,
    )
    ax.add_patch(c_v2)
    ax.text(
        0.030,
        0.844,
        "Cabang 1 — MiniFASNetV2  |  Skala Crop: 2,7×  |  148 Layer  |  434.560 Parameter  |  keep_dict['1.8M_'] (tanpa SE)",
        ha="left",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color="#1B4965",
        zorder=3,
    )

    c_v1 = FancyBboxPatch(
        (cont_x, 0.190),
        cont_w,
        0.322,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor="#FFFFFF",
        edgecolor="#4E8DB8",
        linewidth=1.4,
        zorder=1,
    )
    ax.add_patch(c_v1)
    ax.text(
        0.030,
        0.489,
        "Cabang 2 — MiniFASNetV1SE  |  Skala Crop: 4,0×  |  172 Layer  |  433.586 Parameter  |  keep_dict['1.8M'] (+ SEModule)",
        ha="left",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color="#123C69",
        zorder=3,
    )

    # ------------------------------------------------------------------
    # 3. Kolom blok per stage (11 blok sejajar dengan jarak panah yang jelas)
    # ------------------------------------------------------------------
    n_cols = 11
    left_margin = 0.028
    right_edge = cont_x + cont_w - 0.010
    gap = 0.013
    total_w = right_edge - left_margin
    box_w = (total_w - gap * (n_cols - 1)) / n_cols
    box_h = 0.242

    y_v2 = 0.568
    y_v1 = 0.213

    SAME_BG = "#EBF3FB"
    SAME_ED = "#87AFD4"
    DIFF_V2_BG = "#D4E6F8"
    DIFF_V2_ED = "#3F78AD"
    DIFF_V1_BG = "#BFE3EC"
    DIFF_V1_ED = "#186482"
    HEAD_BG = "#1D5B79"
    HEAD_ED = "#103B52"
    CROP_BG = "#FFF4DB"
    CROP_ED = "#C88A1E"

    v2_blocks = [
        ("Crop 2,7×", "FaceCropper\n80×80×3\n(fokus wajah)", CROP_BG, CROP_ED, "#4A3200", "#5E4309"),
        ("conv1", "Conv 3×3, s=2\n+ BN + PReLU\n40×40×32", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("conv2_dw", "DW Conv 3×3, s=1\n+ BN + PReLU\n40×40×32", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("conv_23", "Depth_Wise s=2\n1×1→DW→1×1 lin.\n20×20×64", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("conv_3", "Residual ×4\nTanpa SE\nch: 13,13,13,13\n20×20×64", DIFF_V2_BG, DIFF_V2_ED, "#0B3954", "#1B4965"),
        ("conv_34", "Depth_Wise s=2\n1×1→DW→1×1 lin.\n10×10×128", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("conv_4", "Residual ×6\nTanpa SE\nch: 231,52..26\n10×10×128", DIFF_V2_BG, DIFF_V2_ED, "#0B3954", "#1B4965"),
        ("conv_45", "Depth_Wise s=2\n1×1→DW→1×1 lin.\n5×5×128", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("conv_5", "Residual ×2\nTanpa SE\nch: 26,26\n5×5×128", DIFF_V2_BG, DIFF_V2_ED, "#0B3954", "#1B4965"),
        ("conv_6", "sep: 1×1+BN+PReLU\ndw: DW 5×5 + BN\nFlatten → 512", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("head V2", "Lin 512→128 + BN\nDropout(0,20)\nLin 128→3\nSoftmax → p_V2", HEAD_BG, HEAD_ED, "#FFFFFF", "#E6F2F8"),
    ]

    v1_blocks = [
        ("Crop 4,0×", "FaceCropper\n80×80×3\n(+ konteks latar)", CROP_BG, CROP_ED, "#4A3200", "#5E4309"),
        ("conv1", "Conv 3×3, s=2\n+ BN + PReLU\n40×40×32", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("conv2_dw", "DW Conv 3×3, s=1\n+ BN + PReLU\n40×40×32", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("conv_23", "Depth_Wise s=2\n1×1→DW→1×1 lin.\n20×20×64", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("conv_3", "ResidualSE ×4\n+ SE blok ke-4\nch: 13,26,13,52\n20×20×64", DIFF_V1_BG, DIFF_V1_ED, "#0B3954", "#103B52"),
        ("conv_34", "Depth_Wise s=2\n1×1→DW→1×1 lin.\n10×10×128", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("conv_4", "ResidualSE ×6\n+ SE blok ke-6\nch: 154,52..26\n10×10×128", DIFF_V1_BG, DIFF_V1_ED, "#0B3954", "#103B52"),
        ("conv_45", "Depth_Wise s=2\n1×1→DW→1×1 lin.\n5×5×128", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("conv_5", "ResidualSE ×2\n+ SE blok ke-2\nch: 26,26\n5×5×128", DIFF_V1_BG, DIFF_V1_ED, "#0B3954", "#103B52"),
        ("conv_6", "sep: 1×1+BN+PReLU\ndw: DW 5×5 + BN\nFlatten → 512", SAME_BG, SAME_ED, "#102A43", "#243B53"),
        ("head V1SE", "Lin 512→128 + BN\nDropout(0,75)\nLin 128→3\nSoftmax → p_V1SE", HEAD_BG, HEAD_ED, "#FFFFFF", "#E6F2F8"),
    ]

    for i in range(n_cols):
        bx = left_margin + i * (box_w + gap)

        t2, b2, fc2, ec2, tc2, bc2 = v2_blocks[i]
        draw_box(ax, bx, y_v2, box_w, box_h, t2, b2, fc2, ec2, tc2, bc2, lw=1.7 if i in (4, 6, 8, 10) else 1.2)

        t1, b1, fc1, ec1, tc1, bc1 = v1_blocks[i]
        draw_box(ax, bx, y_v1, box_w, box_h, t1, b1, fc1, ec1, tc1, bc1, lw=1.8 if i in (4, 6, 8, 10) else 1.2)

        if i < n_cols - 1:
            nx = bx + box_w
            draw_arrow(ax, nx + 0.001, y_v2 + box_h / 2, nx + gap - 0.001, y_v2 + box_h / 2)
            draw_arrow(ax, nx + 0.001, y_v1 + box_h / 2, nx + gap - 0.001, y_v1 + box_h / 2)

    # ------------------------------------------------------------------
    # 4. Bagian Bawah: Legenda, Ensemble Average, Keputusan Liveness
    # ------------------------------------------------------------------
    bot_y = 0.028
    bot_h = 0.098

    leg_x, leg_w = 0.018, 0.220
    leg_patch = FancyBboxPatch(
        (leg_x, bot_y),
        leg_w,
        bot_h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor="#FFFFFF",
        edgecolor="#B0C4D8",
        linewidth=1.2,
        zorder=2,
    )
    ax.add_patch(leg_patch)
    ax.text(leg_x + 0.012, bot_y + 0.079, "Keterangan Warna:", fontsize=8.0, fontweight="bold", color="#102A43", va="center")
    items = [
        (SAME_BG, SAME_ED, "Blok identik (V2 & V1SE)"),
        (DIFF_V2_BG, DIFF_V2_ED, "Blok Residual V2 (tanpa SE)"),
        (DIFF_V1_BG, DIFF_V1_ED, "Blok ResidualSE V1SE (+SE)"),
    ]
    for idx, (fc, ec, label) in enumerate(items):
        ry = bot_y + 0.056 - idx * 0.020
        ax.add_patch(FancyBboxPatch((leg_x + 0.012, ry - 0.006), 0.014, 0.012, boxstyle="round,pad=0.0,rounding_size=0.003", facecolor=fc, edgecolor=ec, lw=1.1, zorder=3))
        ax.text(leg_x + 0.032, ry, label, fontsize=7.0, color="#243B53", va="center", zorder=3)

    ens_x, ens_w = 0.268, 0.315
    draw_box(
        ax,
        ens_x,
        bot_y,
        ens_w,
        bot_h,
        "Ensemble Average (fas/predictor.py)",
        "avg_pred = (p_V2 + p_V1SE) / 2   |   Skor Real = avg_pred[1]",
        "#FFFFFF",
        "#1D5B79",
        "#102A43",
        "#243B53",
        lw=1.8,
        title_size=9.0,
        body_size=8.0,
    )

    dec_x, dec_w = 0.625, 0.357
    draw_box(
        ax,
        dec_x,
        bot_y,
        dec_w,
        bot_h,
        "Keputusan Liveness (Anti-Spoofing)",
        "REAL jika argmax(avg_pred) == 1  DAN  Skor Real >= fas_threshold (0,42)",
        "#E6F6EC",
        "#2A7B4F",
        "#134E2E",
        "#1B5E3A",
        lw=1.8,
        title_size=9.0,
        body_size=8.0,
    )

    # Routing panah V2 (melalui jalur kanan luar x=0.972) & V1SE (dari bawah head V1SE) ke Ensemble Average
    head_cx = left_margin + 10 * (box_w + gap) + box_w / 2
    head_rx = left_margin + 10 * (box_w + gap) + box_w
    bus_y = 0.156
    ens_cx = ens_x + ens_w / 2

    # Cabang 1 (V2): kanan dari head V2 -> koridor kanan (x=0.972) -> turun ke bus_y -> ke ens_cx
    ax.plot(
        [head_rx, 0.972, 0.972, ens_cx],
        [y_v2 + box_h / 2, y_v2 + box_h / 2, bus_y + 0.010, bus_y + 0.010],
        color="#3F78AD",
        lw=1.6,
        zorder=2,
    )
    # Cabang 2 (V1SE): turun dari bawah head V1SE -> bus_y -> ke ens_cx
    ax.plot(
        [head_cx, head_cx, ens_cx],
        [y_v1, bus_y, bus_y],
        color="#1D5B79",
        lw=1.6,
        zorder=2,
    )
    # Gabungan panah masuk ke atas Ensemble Average
    draw_arrow(ax, ens_cx, bus_y + 0.010, ens_cx, bot_y + bot_h + 0.002, color="#1D5B79", lw=1.7)

    # Panah Ensemble Average -> Keputusan Liveness
    draw_arrow(ax, ens_x + ens_w + 0.002, bot_y + bot_h / 2, dec_x - 0.002, bot_y + bot_h / 2, color="#1D5B79", lw=1.8)

    png_path = OUT_DIR / "arsitektur_minifasnet_2cabang.png"
    svg_path = OUT_DIR / "arsitektur_minifasnet_2cabang.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.16)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"[OK] PNG tersimpan: {png_path}")
    print(f"[OK] SVG tersimpan: {svg_path}")


if __name__ == "__main__":
    build_diagram()
