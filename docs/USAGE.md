# 使い方ガイド(はじめての人向け)

このガイドは、**手元で動かして確かめる → 自分のロボットに組み込む → 現場で運用する** の順に説明します。
先に知っておいてほしいこと:

- 評価はすべてシミュレータです。**実機では未検証**なので、実機で動かすときは人が見ていて、すぐ非常停止できる状態にしてください。
- 位置推定の主役は **LiDAR** です。VLM(画像を見る AI)は位置推定の精度を上げませんでした(結果は [README](../README.md) と [まとめ](final_report_20261228.md))。VLM は「指示の理解」「物・標識の特定」に使います。
- 駆動(`cmd_vel`)は出しません。位置の候補と、Nav2 へのゴールを出すだけです。

全体像は次の 2 枚です。

![ハイブリッド構成](images/architecture.svg)

---

## 0. 何をしたいか選ぶ

| やりたいこと | 使う部品 | 読む節 |
|---|---|---|
| 起動直後・迷子のとき、地図上の自分の位置を求めたい | `hamada-lost-recovery` | 1〜3 |
| 「あそこの標識まで行って」と指示して移動させたい | `hamada-goto` | 4 |
| 人についていかせたい | `hamada-goto`(追従) | 4.4 |
| 現場に置くときの準備と注意を知りたい | 運用ガイド | 5 |

---

## 1. 手元で動かす(GPU も ROS もいりません)

```bash
git clone https://github.com/hamadareo/hamada-lost-recovery.git
cd hamada-lost-recovery/hamada_lost_recovery
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
python examples/example_minimal.py      # 合成データで一通り動く
pytest tests/test_core.py               # 合成データだけの試験
```

`example_minimal.py` は、小さな合成地図と合成スキャンで、候補の生成から結果の取り出しまでを動かします。画面に候補の姿勢(x, y, yaw)と、どの経路で答えたか(`route`)、その理由が出れば成功です。

> 注意: `tests/` の一部(goto の再位置推定・標識確認・人の介在・parity)は、研究環境の生成データを前提にしているので、そのままでは動きません。

---

## 2. 迷子復帰(hamada-lost-recovery)の使い方

### 2.1 仕組み

![迷子復帰のパイプライン](images/pipeline.svg)

1. 通常は LiDAR + AMCL が位置を追います。
2. 位置の一致度が落ちる、起動直後で事前の位置がない、などのときだけ「迷っている」と判定します。
3. LiDAR の 1 周分の距離プロファイルを、地図 DB と全回転探索で照合し、候補を 5 件作ります。
4. 確信できればその位置を返し(AMCL の初期粒子に使えます)、確信できなければ少し動いて撮り直し、それでも迷えば人に確認します。

### 2.2 地図 DB を用意する(いちばん大事な準備)

精度を決める最大の要因は、**地図 DB を作るときの走行数** です。

![DB の走行数と精度](images/db_coverage.svg)

- **同じ環境を 5〜7 走行**してから使うのが目安です(1 走行だと 0.31、5 走行で 0.83)。
- **LiDAR の取り付け高さを、DB を作ったときと合わせて**ください。0.8 m 以上ずれる場合は走行を足します。
- 走行ごとに、スキャンと、その時の姿勢(SLAM / AMCL の推定でよい)を記録します。

```bash
# 画像 + 姿勢で場所画像 DB を作る例(src_dir/ に画像と poses.json({"a.png": [x, y, yaw], ...}))
hamada-lost-recovery build-db src_dir my_db/
```

LiDAR 側の DB は `LidarPlaceDB` クラスで作ります(スキャンと姿勢の組)。使い方の例は `hamada_lost_recovery/README.md` と `examples/` を見てください。

### 2.3 Python から呼ぶ

```python
from hamada_lost_recovery import HamadaLostRecovery

m = HamadaLostRecovery.from_pretrained(
    "hamada-lost-recovery-4b", map="my_map.yaml", db="my_db/",
)
res = m.localize(image=img, scan=scan, prior_pose=(x, y, yaw))   # 迷っているときだけ重い処理が走る

res.pose                 # 最有力の (x, y, yaw)
res.candidates           # 上位 k 件(source、scan_score つき)
res.route, res.reason    # どの経路で答えたか(lidar_only / lidar_global / ...)と日本語の理由
res.vlm_called           # VLM を呼んだか
res.initialpose()        # ROS の /initialpose と同じ形の dict
res.particle_seeds(200)  # AMCL の初期粒子にする (200, 3)
```

`mode` は次の 3 つです。

| mode | 動き | いつ使うか |
|---|---|---|
| `lidar_only` | LiDAR だけ。**まずこれを使ってください** | 通常。最終評価でも VLM と同じ精度でした |
| `proposed` | 迷ったときだけ画像検索 + VLM も使う | 画像に手がかりが多い環境を試すとき |
| `always_vlm` | 毎回 VLM(比較用) | 実験用 |

### 2.4 迷い具合の見方(確信度の規則)

最終評価(heldout、N=5)での、規則ごとの誤確信率です。「確信したのに 1 m 以外だった」割合で、低いほどよい指標です。

![誤確信率](images/false_confidence.svg)

- どの規則も、目標(誤確信率 0.05 以下)に届いていません。
- **DB を 2 走行にすると a の誤確信が 0.138 → 0.050 まで下がりました。** しきい値をいじる前に、まず走行数を増やしてください。
- 確信しても、ロボットが動き出す前に**もう一度確認する**運用をおすすめします。

### 2.5 サーバーとして動かす(Jetson などの軽い端末から呼ぶ)

```bash
# GPU 機側
export HAMADA_LOST_RECOVERY_HOME=/path/to/home
python3 -c "import secrets;print(secrets.token_urlsafe(32))" > token.txt && chmod 600 token.txt
hamada-lost-recovery serve --model hamada-lost-recovery-4b --map my_map.yaml --db my_db/ \
    --port 8830 --token-file token.txt          # 既定は 127.0.0.1 だけで待ち受け
```

```python
# ロボット側(標準ライブラリ + numpy だけで動くクライアント)
from hamada_lost_recovery.client import HamadaLostRecoveryClient
c = HamadaLostRecoveryClient("http://server:8830", token=open("token.txt").read().strip(), timeout=5)
r = c.localize(image=frame, scan=scan, prior_pose=pose)
# 通信断・遅延なら fallback=True(姿勢なし)で返る → LiDAR だけで続ける
```

- サーバーのポートを**インターネットに直接公開しない**でください(VPN、またはトークン + TLS)。
- 画像はサーバーに保存されません。

### 2.6 ROS 2 に組み込む

```bash
ros2 run hamada_lost_recovery_ros hamada_lost_recovery_node --ros-args \
    -p model:=hamada-lost-recovery-4b -p map_yaml:=my_map.yaml -p db:=my_db/ \
    -p server_url:=http://server:8830        # 軽い端末ならサーバー経由
```

`/scan`・カメラ画像・`/amcl_pose` を受け、迷ったときだけ `/initialpose` を出します。結果の JSON は `/hamada_lost_recovery/result` です。**実機での動作は未確認**です。

### 2.7 LiDAR の向きに注意

シミュレータのデータはビーム 0 が後方(π)でした。実機の LiDAR は機種・取り付けで向きが違います。**使う前に、既知の移動量で補正の符号を確かめ、必要なら `LidarPlaceDB(scan_offset_rad=...)` を指定してください。** これを確かめないと、位置の補正が逆向きに効きます。

---

## 3. 誘拐(持ち上げられた・押された)への備え

移動中に急に位置がずれることを想定した「誘拐ガード」が入っています。

- 位置の一致度が急に落ちたら「位置不明」とみなし、**最大速度を 0.20 m/s に落とします**。
- 確信できるまで探索し、確信できなければ人に聞き返します。
- 結果(シミュレータ): 誤った位置での走行距離が 148 m → 32 m に減りました。ただし、タスクの成功率は少し下がります(tune で 8/30 → 6/30)。
- 弱点: 倉庫のような**同じ通路が続く環境**では、確信した誤回復が 1 件ありました。繰り返し構造のある場所では、確信後の再確認を必須にしてください。

---

## 4. 目的地移動と追従(hamada-goto)

![hamada-goto の流れ](images/goto_flow.svg)

### 4.1 まず配線の確認(GPU・ROS なし)

```bash
hamada-goto demo                          # toy の世界で一通り動く(VLM は「正解を知る偽物」)
hamada-goto parse "赤い消火器のそばへ"       # 指示 → 構造化(JSON)。--llm-url で LLM も使う
```

### 4.2 サーバーの起動とネットワーク

```bash
python3 -c "import secrets;print(secrets.token_urlsafe(32))" > goto.token && chmod 600 goto.token
hamada-goto serve --map map.yaml --vlm-url http://127.0.0.1:8000/v1 --model qwen35-9b \
    --host <VPN のアドレス> --port 8840 --token-file goto.token --semantic-map semantic_map.json
```

- ローカルの VLM は vLLM などで別に起動しておきます(`--vlm-url`)。
- ロボット側のノードは `ros2/hamada_goto_ros/` にあります。`server_url` / `token_file` を設定します。
- 詳しい構成・ネットワーク・障害時の挙動表は [`GOTO_HYBRID.md`](../hamada_lost_recovery/docs/GOTO_HYBRID.md)、Jetson の準備は [`GOTO_JETSON_SETUP.md`](../hamada_lost_recovery/docs/GOTO_JETSON_SETUP.md)。

### 4.3 指示の出し方と結果

```bash
# ロボット側の HTTP(既定は 127.0.0.1。他のアドレスに出すときはトークン必須)
hamada-goto send --robot-url http://127.0.0.1:8850 --token-file tok "青い箱まで行って"
hamada-goto send --robot-url http://127.0.0.1:8850 --token-file tok --status        # 状態

# ROS トピックでも指示できる
ros2 topic pub --once /hamada_goto/command std_msgs/String "{data: '青い箱まで行って'}"
```

指示の例と、返ってくる `status` は次のとおりです。

| 言い方 | 動き |
|---|---|
| 「トイレの標識まで行って」「赤い消火器のそばへ」 | 意味地図を引く → 無ければ探索 → Nav2 へゴール → 近づいたら再確認 |
| 「非常口はどこ?」 | 探索して座標と根拠を返すだけ(向かわない) |
| 「トイレ、消火器、非常口を順に回って」 | 順に処理。途中で止まったらそこで報告 |
| 「ここを持ち場にして」→「持ち場に戻って」 | 現在地を保存して、戻る |
| 「消火器と非常口の標識があるか確認して」 | 見て確かめて、あり/なしを報告 |
| 「止まれ」 | **ローカルで即時**に止まる(サーバー不要) |

| status | 意味 | 次の一手 |
|---|---|---|
| `arrived` | 着いて再確認も通った | 完了を報告 |
| `ask` | 候補が複数・指示があいまい(質問文つき) | 質問して、答えで再指示 |
| `not_found` | 見つからない | 「ありません」と報告 |
| `refused` | 立入禁止、または通信断で新規指示を受けない | 理由を伝える |
| `lost` / `timeout` / `error` | 見失った / 時間切れ / 到達できない | 報告して再指示 |

> 「見つからない」は「探した範囲では」という意味です。棚の奥などでは見落とすことがあります。

### 4.4 人についていく(追従)

- 「あの青い服の人についてきて」のように、**見た目で指名**します。以後の追跡は、ロボット側の **LiDAR** が行います(サーバーへは見た目確認のときだけ 1 枚送ります)。
- 追従距離の既定は 1.5 m、**最小距離は 1.0 m**(下回ったら必ずゴールを取り消して停止)。
- 見失ったら、最後に見た位置の周りを探し、見つからなければ**停止して報告**します。
- **顔認識・個人特定はしません。人の画像は保存せず、意味地図にも人は入りません。**
- 最終評価では、追従の見失いなし 22/28(基準 0.80 に僅かに届かず)、距離維持は平均 0.278(未達)でした。**人のそばで使うのは、人が見ていて、すぐ止められるときだけ**にしてください。

### 4.5 結果の目安(最終評価、凍結 6 世界)

![目的地移動の最終評価](images/goto_criteria.svg)

接地・到達・追従は基準に届きませんでした。現場では「ask(聞き返す)」と「not_found」を前提にした運用にしてください。

### 4.6 立入禁止区域

「立入禁止」「DANGER」の標識を見つけると、標識の周り 2 m を禁止ゾーンとして意味地図に保存します。Nav2 に渡すマスクを出力できます。

```bash
hamada-goto keepout semantic_map.json --map map.yaml --out keepout_mask
# keepout_mask.pgm / .yaml → Nav2 の costmap_filters の mask_yaml_file に指定
```

ゾーンは半径で、実際の区域の形ではありません。区域がわかっているなら、Nav2 の keepout を直接設定してください。

---

## 5. 現場に置くときのチェックリスト

- [ ] 同じ環境の走行を **5〜7 回**記録して DB を作った(LiDAR の高さを合わせた)
- [ ] LiDAR のビーム 0 の向きを、既知の移動量で確かめた(`scan_offset_rad`)
- [ ] 位置が確信できたあとも、動き出す前に**もう一度確認**する運用にした
- [ ] 倉庫などの同じ通路が続く場所では、確信後の再確認を必須にした
- [ ] 通信が切れたときの挙動(切断 3 秒で停止、新規指示は拒否)を試した
- [ ] サーバーのポートをインターネットに直接公開していない(VPN またはトークン + TLS)
- [ ] 非常停止がすぐ押せる。人が見ている

### 完成版の既定で良くなったこと

![完成版の既定](images/improvements.svg)

従来の動作に戻したいときは、環境変数で戻せます。

| 項目 | 完成版の既定 | 従来へ戻す |
|---|---|---|
| 追従の切断判定 | 3 秒 | `GOTO_LINK_DOWN_AFTER_S=0` |
| 呼び出しの再送 | 応答待ち 2 秒 × 再試行 2 | `GOTO_CALL_ACK_S=0` `GOTO_CALL_RETRIES=0` |

詳しい準備と、規則の更新案は [現場運用ガイド](field_operating_guide_20261226.md) と [まとめ](final_report_20261228.md) の §4 を見てください。ただし運用ガイドの規則 a/ab の推奨は、最終評価の heldout では支持されませんでした(まとめの §4.3)。

---

## 6. うまくいかないとき

| 症状 | 確認すること |
|---|---|
| 候補がいつも外れる | DB の走行数(1 走行だと 0.43 程度)。LiDAR の高さの食い違い。ビーム 0 の向き |
| 確信したのに位置が違う | 同じ通路が続く環境ではないか。DB を足す。確信後の再確認 |
| 通信が切れると止まる | 仕様です(切断 3 秒)。復旧しても追従は自動では再開しません |
| 「見つからない」が返る | 探索範囲と制限時間(既定 300 秒)。棚の奥は見落としうる |
| 「聞き返し(ask)」が多い | 指示を具体的に(色・種類・数・「一番近い」)。曖昧な指示は仕様どおり聞き返す |

## 7. もっと詳しく

- [README](../README.md): 目的、最終評価の結果、限界、データリーク対策
- [まとめ](final_report_20261228.md): 各段階の結果、採否、未達の規則
- [現場運用ガイド](field_operating_guide_20261226.md)
- `hamada_lost_recovery/README.md`: パッケージの詳細(モデル管理、LiDAR 候補のオプション)
- `hamada_lost_recovery/docs/`: goto の使い方の想定、ハイブリッド構成、Jetson の準備
