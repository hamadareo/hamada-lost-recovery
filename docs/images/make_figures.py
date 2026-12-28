#!/usr/bin/env python3
"""README / USAGE 用の図(SVG)を作る。標準ライブラリだけで動く。

数値は docs/final_report_20261228.md の最終評価の値をそのまま写したもの。
実行: python3 docs/images/make_figures.py   (このファイルと同じフォルダに *.svg を書く)
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent
FONT = "Hiragino Sans, Noto Sans JP, Yu Gothic, Meiryo, sans-serif"
INK, MUTED, GRID = "#1f2933", "#6b7280", "#e5e7eb"
BLUE, GREEN, ORANGE, RED, GRAY = "#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#9ca3af"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h = w, h
        self.parts = []
        self.title = title

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=14, color=INK, anchor="start", weight="normal"):
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                 f'font-weight="{weight}">{esc(s)}</text>')

    def rect(self, x, y, w, h, fill, stroke="none", rx=6, sw=1.5):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def line(self, x1, y1, x2, y2, color=GRID, sw=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d}/>')

    def arrow(self, x1, y1, x2, y2, color=MUTED, sw=2):
        self.line(x1, y1, x2, y2, color, sw)
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        for da in (2.7, -2.7):
            self.line(x2, y2, x2 + 10 * math.cos(a + da), y2 + 10 * math.sin(a + da), color, sw)

    def box(self, x, y, w, h, lines, fill="#eff6ff", stroke=BLUE, size=14, weight="bold"):
        self.rect(x, y, w, h, fill, stroke)
        n = len(lines)
        y0 = y + h / 2 - (n - 1) * (size + 4) / 2 + size / 3
        for i, s in enumerate(lines):
            self.text(x + w / 2, y0 + i * (size + 4), s, size if i == 0 else size - 2,
                      INK if i == 0 else MUTED, "middle", weight if i == 0 else "normal")

    def save(self, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
                f'height="{self.h}" font-family="{FONT}" role="img" aria-label="{esc(self.title)}">'
                f'<title>{esc(self.title)}</title><rect width="100%" height="100%" fill="white"/>')
        (OUT / name).write_text(head + "".join(self.parts) + "</svg>", encoding="utf-8")


def bar_chart(name, title, subtitle, items, ymax=1.0, target=None, target_label="", unit_fmt="{:.3f}",
              width=760, height=380):
    """items: [(label, value, color)]"""
    s = Svg(width, height, title)
    s.text(30, 34, title, 20, INK, weight="bold")
    s.text(30, 58, subtitle, 13, MUTED)
    x0, x1, y0, y1 = 70, width - 30, 90, height - 70
    for i in range(0, 6):
        v = ymax * i / 5
        y = y1 - (y1 - y0) * i / 5
        s.line(x0, y, x1, y, GRID)
        s.text(x0 - 8, y + 4, f"{v:.2f}" if ymax <= 1.0 else f"{v:.0f}", 12, MUTED, "end")
    n = len(items)
    slot = (x1 - x0) / n
    bw = min(70, slot * 0.6)
    for i, (label, val, col) in enumerate(items):
        cx = x0 + slot * (i + 0.5)
        h = (y1 - y0) * min(val, ymax) / ymax
        s.rect(cx - bw / 2, y1 - h, bw, h, col, rx=4)
        s.text(cx, y1 - h - 6, unit_fmt.format(val), 13, INK, "middle", "bold")
        for j, part in enumerate(label.split("\n")):
            s.text(cx, y1 + 20 + j * 16, part, 13, INK if j == 0 else MUTED, "middle")
    if target is not None:
        y = y1 - (y1 - y0) * target / ymax
        s.line(x0, y, x1, y, RED, 2, "6 4")
        s.text(x1, 78, "赤い点線 = " + target_label, 12, RED, "end")
    s.save(name)


def before_after(name, title, subtitle, rows, width=760):
    """rows: [(label, before, after, unit, lower_is_better)]"""
    height = 140 + 90 * len(rows)
    s = Svg(width, height, title)
    s.text(30, 34, title, 20, INK, weight="bold")
    s.text(30, 58, subtitle, 13, MUTED)
    x0, x1 = 100, width - 110
    for i, (label, b, a, unit, lower) in enumerate(rows):
        y = 110 + i * 90
        m = max(b, a)
        s.text(30, y - 10, label, 14, INK, weight="bold")
        for k, (tag, v, col) in enumerate((("従来", b, GRAY), ("完成版", a, GREEN))):
            w = (x1 - x0) * v / m
            yy = y + k * 28
            s.rect(x0, yy, w, 22, col, rx=3)
            s.text(x0 - 8, yy + 16, tag, 12, MUTED, "end")
            s.text(x0 + w + 8, yy + 16, f"{v:g}{unit}", 13, INK)
    s.save(name)


def architecture():
    s = Svg(900, 430, "ハイブリッド構成(ロボットとサーバー)")
    s.text(30, 36, "ハイブリッド構成: 速い判断はロボット、重い理解はサーバー", 20, INK, weight="bold")
    s.rect(30, 60, 400, 330, "#f0fdf4", GREEN, 10, 2)
    s.text(230, 86, "ロボット側(Jetson Orin Nano など)", 15, GREEN, "middle", "bold")
    s.box(55, 104, 350, 52, ["LiDAR + AMCL", "通常の自己位置推定(リアルタイム)"], "#ffffff", GREEN)
    s.box(55, 168, 350, 52, ["Nav2 / 非常停止 / 速度制限", "計画・回避・駆動、人との最小距離"], "#ffffff", GREEN)
    s.box(55, 232, 350, 52, ["迷子の検知 + LiDAR 候補生成", "距離プロファイル照合(候補 5 件)"], "#ffffff", GREEN)
    s.box(55, 296, 350, 70, ["縮退制御(通信監視)", "切断 3 秒で停止 / 人の追従は LiDAR で継続", "新しい指示は拒否、停止指示は常に有効"], "#ffffff", GREEN, 13)
    s.rect(470, 60, 400, 330, "#eff6ff", BLUE, 10, 2)
    s.text(670, 86, "サーバー側(GPU 機、ローカル VLM)", 15, BLUE, "middle", "bold")
    s.box(495, 104, 350, 52, ["指示の理解(LLM)", "「あそこの標識まで行って」→ 構造化"], "#ffffff", BLUE)
    s.box(495, 168, 350, 52, ["接地(VLM / 文字読み)", "物・標識・人を画像から特定"], "#ffffff", BLUE)
    s.box(495, 232, 350, 52, ["意味地図(正本)", "物の位置・観測回数・確信度"], "#ffffff", BLUE)
    s.box(495, 296, 350, 70, ["候補の選択(任意)", "VLM は精度を上げないため既定では使わない", "画像は保存しない"], "#ffffff", BLUE, 13)
    s.arrow(432, 200, 468, 200, MUTED)
    s.arrow(468, 230, 432, 230, MUTED)
    s.text(450, 190, "縮小JPEG", 11, MUTED, "middle")
    s.text(450, 250, "目標点", 11, MUTED, "middle")
    s.text(450, 412, "通信は VPN またはトークン + TLS。切れても LiDAR だけで安全に止まる。", 13, MUTED, "middle")
    s.save("architecture.svg")


def pipeline():
    s = Svg(940, 360, "迷子復帰のパイプライン")
    s.text(30, 36, "迷子復帰のパイプライン(迷ったときだけ動く)", 20, INK, weight="bold")
    s.box(30, 70, 150, 64, ["LiDAR + AMCL", "通常運転"], "#f0fdf4", GREEN)
    s.box(215, 70, 170, 64, ["迷いの判定", "一致度・全域チェック"], "#fffbeb", ORANGE)
    s.box(420, 70, 200, 64, ["LiDAR 距離プロファイル照合", "全回転探索 → 候補 5 件"], "#eff6ff", BLUE)
    s.box(655, 70, 130, 64, ["確信度の判定", "規則 base / a / ab"], "#fffbeb", ORANGE)
    s.box(815, 70, 100, 64, ["位置を返す", "AMCL の初期粒子"], "#f0fdf4", GREEN)
    for a, b in ((180, 215), (385, 420), (620, 655), (785, 815)):
        s.arrow(a, 102, b - 2, 102)
    s.text(300, 160, "迷っていない間は何もしない", 12, MUTED, "middle")
    s.box(655, 210, 130, 56, ["再観測", "動いて再照合(N ≤ 5)"], "#fffbeb", ORANGE, 13)
    s.box(815, 210, 100, 56, ["人に確認", "それでも迷えば"], "#fef2f2", RED, 13)
    s.arrow(720, 136, 720, 208)
    s.text(730, 176, "確信できない", 12, MUTED)
    s.arrow(785, 238, 813, 238)
    s.arrow(655, 238, 620, 238)
    s.box(420, 210, 200, 56, ["(任意)VLM が候補を選ぶ", "最終評価では差 +0.000"], "#f3f4f6", GRAY, 13)
    s.arrow(520, 136, 520, 208, GRAY)
    s.rect(30, 290, 885, 52, "#f9fafb", GRID, 8)
    s.text(472, 312, "誘拐ガード: 位置の一致度が急に落ちたら「位置不明」として最大速度 0.20 m/s に落とし、", 13, INK, "middle")
    s.text(472, 332, "確信できるまで探索・聞き返しを行う(誤った位置での走行 148 m → 32 m)。", 13, INK, "middle")
    s.save("pipeline.svg")


def goto_flow():
    s = Svg(940, 300, "hamada-goto の流れ")
    s.text(30, 36, "hamada-goto: 指示から到着まで", 20, INK, weight="bold")
    xs = [30, 215, 400, 585, 770]
    labels = [
        (["指示を聞く", "「トイレの標識まで行って」"], "#eff6ff", BLUE),
        (["理解(LLM)", "目標・停止距離・条件へ構造化"], "#eff6ff", BLUE),
        (["意味地図を引く", "無ければ探索して見つける"], "#eff6ff", BLUE),
        (["Nav2 へゴール", "約 3.5 m で近距離再確認"], "#f0fdf4", GREEN),
        (["結果を返す", "arrived / ask / not_found ..."], "#f0fdf4", GREEN),
    ]
    for x, (t, f, c) in zip(xs, labels):
        s.box(x, 70, 170, 70, t, f, c, 13)
    for i in range(4):
        s.arrow(xs[i] + 170, 105, xs[i + 1] - 2, 105)
    s.rect(30, 175, 885, 100, "#f9fafb", GRID, 8)
    s.text(50, 202, "安全側の動き", 14, INK, weight="bold")
    s.text(50, 226, "・候補が複数 → ask(聞き返す)  ・見つからない → not_found  ・立入禁止区域 → refused", 13, INK)
    s.text(50, 248, "・通信断 → 新規指示は拒否、追従は停止  ・「止まれ」はローカルで即時", 13, INK)
    s.text(50, 268, "・駆動(cmd_vel)は出さない。ゴールを出すだけで、駆動は Nav2 が担当。", 13, MUTED)
    s.save("goto_flow.svg")


def main():
    architecture()
    pipeline()
    goto_flow()
    bar_chart("db_coverage.svg", "地図 DB の走行数と精度(最大のてこ)",
              "別の合成コースでの測定。top1 = 最終位置が 1 m 以内に入った割合",
              [("1 走行", 0.306, GRAY), ("3 走行", 0.583, ORANGE), ("5 走行", 0.830, GREEN), ("7 走行", 0.875, GREEN)],
              target=0.5, target_label="目標 0.5")
    bar_chart("heldout_top1.svg", "最終評価(heldout 16 環境)の top1",
              "LiDAR のみ、環境単位。DB 1 走行と DB 2 走行(副)",
              [("全体\nDB 1 走行", 0.434, ORANGE), ("lab", 0.650, BLUE), ("other", 0.381, BLUE),
               ("warehouse", 0.281, BLUE), ("全体\nDB 2 走行", 0.622, GREEN)],
              target=0.5, target_label="目標 0.5")
    bar_chart("false_confidence.svg", "迷いの判定規則ごとの誤確信率(heldout、N=5)",
              "確信したのに 1 m 以外だった割合。低いほどよい(DB 1 走行 / DB 2 走行)",
              [("base\nDB 1", 0.036, GREEN), ("a\nDB 1", 0.138, RED), ("ab\nDB 1", 0.153, RED),
               ("a\nDB 2", 0.050, ORANGE), ("ab\nDB 2", 0.058, ORANGE)],
              ymax=0.2, target=0.05, target_label="目標 0.05 以下")
    bar_chart("vlm_role.svg", "VLM を足しても位置推定は変わらない(heldout)",
              "同じ 672 問での top1(DB 1 走行)。他の全試験でも差は +0.000",
              [("LiDAR のみ", 0.430, BLUE), ("常に VLM", 0.430, GRAY)], width=520)
    bar_chart("goto_criteria.svg", "目的地移動・追従の最終評価(凍結 6 世界)",
              "基準(0.80)に対する値。接地・到達・追従は未達、「見つからない」は達成",
              [("接地\nG1", 0.545, ORANGE), ("到達\nR1", 0.444, ORANGE), ("見つからない\nG3", 1.00, GREEN),
               ("追従\nF1", 0.786, ORANGE), ("距離維持\nF2", 0.278, RED)],
              target=0.8, target_label="基準 0.80")
    before_after("improvements.svg", "完成版の既定で良くなったこと",
                 "従来(灰)と完成版(緑)。凍結 6 世界・1 回。短いほど/多いほどよい向きは項目ごとに異なる",
                 [("パケット損失 30% で「拒否」された指示(少ないほどよい)", 32, 9, " 件", True),
                  ("誘拐時に誤った位置で走った距離(短いほどよい)", 148.4, 32.0, " m", True),
                  ("意味地図での到達成功(多いほどよい)", 13, 23, " /30", False)])


if __name__ == "__main__":
    main()
