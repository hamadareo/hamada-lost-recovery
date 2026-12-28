# hamada-lost-recovery — 「hamada モデル」(迷ったときだけローカル VLM を呼ぶ大域的自己位置推定)

LiDAR(AMCL)を基本にして、**自信が低いときだけ** 画像検索(SigLIP 2)+ ローカル VLM(Qwen3.5 + LoRA)で候補位置を選び、粒子の種にします。
LLM のモデルと同じ感覚で、名前で読み込んで 1 回の呼び出しで答えが返ります。

| 名前 | ベース | 速さ(vLLM、1 回、中央値) | 用途 |
|---|---|---|---|
| `hamada-lost-recovery-4b` | Qwen3.5-4B + LoRA | 約 0.4 s | 小。Jetson のようなロボット側 + 近くの GPU サーバー |
| `hamada-lost-recovery-9b` | Qwen3.5-9B + LoRA | 約 0.5 s | 中(主力) |
| `hamada-lost-recovery-27b` | Qwen3.5-27B + LoRA | 約 1.4 s | 大(上限の確認用) |

> 状態: 学習側の検証(val)だけで確認した版です。凍結後の評価(test / 未知環境)は未実施。数値と限界は各モデルカードを見てください。
> 画像の手がかりが少ない世界(壁ばかり)では、画像検索が弱く、LiDAR の全域照合のほうが頼りになります(下の「限界」)。

## 5 分で使う

```bash
pip install -e ".[server]"            # 本体 + REST サーバー。VLM をこのプロセスで動かすなら ".[vlm]"、SigLIP 2 は ".[embed]"
export HAMADA_LOST_RECOVERY_HOME=/path/to/hamada_home      # 重み(adapters/)と地図・DB の置き場所(hamada_models.yaml の home)
hamada-lost-recovery models                    # 使えるモデルの一覧
```

**1. VLM を起動する(どちらか)**
- vLLM(おすすめ): `hamada-lost-recovery vllm-config hamada-lost-recovery-4b > vllm_4b.yaml` で起動設定を出し、vLLM を LoRA つきで起動する(`--enable-lora --lora-modules gloc-lora=<アダプタ>`)。
- 同じプロセス内: `from_pretrained(..., backend="hf")`(サーバー不要。transformers + peft、4B で GPU 約 9 GB)。

**2. 場所画像 DB を用意する**(自分のロボットで集めた画像 + その撮影姿勢。姿勢は SLAM / AMCL の推定でよい)
```bash
# src_dir/ に画像と poses.json({"a.png": [x, y, yaw], ...})
hamada-lost-recovery build-db src_dir my_db/
```

**3. 呼ぶ**
```python
from hamada_lost_recovery import HamadaLostRecovery

m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map="my_map.yaml", db="my_db/")
res = m.localize(image=img, scan=scan, prior_pose=(x, y, yaw))     # 迷っているときだけ VLM が呼ばれる

res.pose                 # 最有力の (x, y, yaw)
res.candidates           # 上位 k 件(source = vlm / retrieval / prior / lidar_global、scan_score つき)
res.route, res.reason    # どの経路で答えたか(lidar_only / vlm / retrieval_fallback / retrieval_verified / lidar_global)と、日本語の理由
res.vlm_called           # VLM を呼んだか
res.timings_ms           # embed / search / vlm / lidar / total
res.initialpose()        # ROS の /initialpose と同じ形の dict(共分散は凍結済みの値)
res.particle_seeds(200)  # AMCL の初期粒子にする (200, 3)
```
最小サンプル: `python examples/example_minimal.py`(合成データ。GPU もサーバーも不要)。

### mode(条件の切り替え)
| mode | 動き |
|---|---|
| `lidar_only` | LiDAR だけ。事前姿勢があれば一致度つきでそのまま返す(追跡は AMCL の仕事)。なければ地図に対する全域スキャン照合 |
| `always_vlm` | 毎回 画像検索 + VLM(比較用) |
| `proposed` | 迷っているときだけ画像検索 + VLM。**迷い** = 一致度が低い / 全域チェックの gap が大きい(誤った場所に収束)/ 事前姿勢がない。しきい値は凍結済み。**2026-12-17 追加(`lidar_fusion`)、2026-12-18 に既定を `multi` に変更**: 迷ったときの候補に LiDAR 全域照合の上位 5 も足し、地図とスキャンの一致度で並べ替えて先頭を返す(画像が手がかりにならない世界でも LiDAR 全域が拾う)。既定の `multi` は、先頭の姿勢はその方式(f2)と同じまま、戻り値に `seed_plan`(複数の種: 画像側の最良 0.5 + LiDAR 全域の 1 位 0.5。重みの合計 1)を付ける。`result.particle_seeds(n)` が重みに従って粒子を撒くので、1 件に絞らず後続の観測で収束させられる(Office の閉ループ模擬で、1 件に絞る f2 の悪化を解消。数値: docs/notes/hlr_multiseed_results_20261218.md)。`HamadaLostRecovery(..., lidar_fusion="off")` か `localize(..., lidar_fusion="off")` で従来の挙動、`"f1"` / `"f2"` で 1 件に絞る方式。 |

`trigger="oneshot"`(既定)は 1 回の呼び出しだけで判定(REST 向き)。`trigger="tuned"` は凍結した連続判定(連続 5 回悪いと迷い、再呼び出しは 20 s 以上あける。ROS の周期ノード向き)。
`m.assess(scan, prior_pose, particles=...)` は GPU を使わない迷い判定だけ(数 ms〜10 ms)。

## REST サーバー(Jetson などの軽い端末から)
```bash
hamada-lost-recovery serve --model hamada-lost-recovery-4b --map my_map.yaml --db my_db/ --port 8830 --token-file token.txt   # 既定は 127.0.0.1 だけ
```
```python
from hamada_lost_recovery.client import HamadaLostRecoveryClient         # 標準ライブラリ + numpy だけ
c = HamadaLostRecoveryClient("http://server:8830", token=open("token.txt").read().strip(), timeout=5)
r = c.localize(image=frame, scan=scan, prior_pose=pose)  # 通信断・遅延なら fallback=True(姿勢なし)で返る → LiDAR だけで続ける
```
`POST /v1/localize`(JSON: `image_b64`(`jpeg_b64` でも可)、`scan`(`{ranges, angle_min, angle_increment}` か RPLIDAR の `[[角度deg, 距離mm], ...]`)、`prior_pose`、`mode`、`k`、`seeds` …)。`GET /v1/models`、`GET /health`。
認証は `X-Token`(`--token-file` / 環境変数 `HAMADA_LOST_RECOVERY_TOKEN`)。画像はサーバーに保存しません。

## ROS 2
`ros2/hamada_lost_recovery_ros/`(ament_python、ノード 1 つ)。`/scan`・カメラ画像・`/amcl_pose` を受け、迷ったときだけ `/initialpose` を出します(`/hamada_lost_recovery/result` に結果の JSON)。
```bash
ros2 run hamada_lost_recovery_ros hamada_lost_recovery_node --ros-args -p model:=hamada-lost-recovery-4b -p map_yaml:=my_map.yaml -p db:=my_db/ -p vlm_url:=http://127.0.0.1:8196/v1
# 軽い端末なら:  -p server_url:=http://server:8830
```
駆動系(`cmd_vel` など)には何も出しません。実機での動作は未確認(静的チェックのみ)。

## モデルの管理(`hamada_models.yaml`)
名前 → (Qwen3.5 のサイズ、LoRA、SigLIP 2、しきい値)を 1 つの YAML で管理します。しきい値の 2 ファイルは sha256 を固定し、変わっていたら読み込みを止めます。
`HAMADA_LOST_RECOVERY_MODELS=/path/to/hamada_models.yaml` で差し替え。ルール: 載せるのは凍結済みの設定と、学習側 val だけで選んだ LoRA だけ。

## 守ってほしいこと(データリーク防止)
- 場所画像 DB に、評価用(test / 未知環境)の画像を入れない(DB のメタ情報が `test` / `unseen` だと読み込みを拒否します)。
- しきい値・プロンプト・画像サイズは学習時と同じ(変えると食い違います)。調整するときは学習・検証用のデータだけで。

## 限界(正直に)
- 学習は Isaac Sim の CG 画像だけ。実機の画像では未評価(実機での検証は未了)。
- 検証(Office の val)では、VLM の 1 m 以内の率(0.79〜0.80)は **画像検索の 1 位だけ(0.81)と同程度**で、上乗せは確認できていません。
- 壁ばかりの世界では画像検索が弱い。Isaac の開発世界(壁が多い)で、検索 1 位が 1 m 以内に入る率は 9%、VLM の答えは 0/30、LiDAR を地図上の候補姿勢で全域照合した成功は 0.745(204 実スキャン)でした。画像の手がかりが少ない現場では `lidar_only` の全域照合が主役になります。
- `confidence` は較正した確率ではなく、LiDAR 一致度(または検索の類似度)です。
- 「候補にない」(該当なし)への対応は弱い(val で 19 件のみ)。

## 旧名について(非推奨)
このモデルは以前 `hamada-gloc` という名前でした。迷子(誘拐・誤った場所への収束)からの復帰が名前から分かるよう、`hamada-lost-recovery` に変えました(中身・しきい値・アダプタは同じ)。
旧名(`hamada-gloc-4b` などのモデル名、`hamada_gloc` パッケージ、`HamadaGloc` クラス、`hamada-gloc` コマンド、環境変数 `HAMADA_GLOC_*`)は、当面の間だけ別名として動き、使うと警告が出ます。新しい名前に直してください。

## 試験
```bash
pip install -e ".[dev]" && pytest          # 合成データだけ。GPU・サーバー・モデルの重みは不要
```

## LiDAR 候補のオプション(2026-12-21、既定は従来どおり)
- lidar_preset="c": 位置補正つき ICP 並べ替え(rerank)、調べる件数 20、統合距離 0.5 m、候補プール 60。既定 None は v0.3.0 の挙動(rerank_keep)。シミュレーション train(1 走行 DB 200 枚)で、候補 1 番が 1 m 以内に入る率が check 0.409 → 0.493(+0.084)。
- LidarPlaceDB(scan_offset_rad=...): ビーム 0 がロボット前方からずれているデータ用(既定 0)。ずれたまま ICP の位置補正を使うと、補正が真の変位と逆向きになる。シミュレーションのデータはビーム 0 が後方(π)で、この設定だった。**実機の LiDAR(例: RPLIDAR)のビーム 0 の向きは機種・取り付けで違い、まだ確認していない。** 実機で使う前に、既知の変位で補正量の符号を確かめ、必要なら scan_offset_rad を指定すること。ROS のスキャンは beams_from_scan で前方 0 に揃うので、角度の設定が正しければ 0 のままでよい。
