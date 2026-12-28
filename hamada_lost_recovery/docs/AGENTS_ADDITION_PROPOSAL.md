# 配布物への組み込み案(適用はまだしていません。zip は再ビルドしていません)

## 1. AGENTS.md に足す節(案)
```
## hamada-goto(物体・標識・人のところへ行く / 人についていく)
- 何をするか: 自然文(日本語・英語)の指示を受け、VLM で物体・標識・人を見つけ、Nav2 の NavigateToPose にゴールを出す。駆動(cmd_vel)はしない。
- 前提: lost-recovery と同じく、サーバー(GPU 機)が VLM・指示理解・意味地図を持ち、ロボット側(Jetson)は Nav2・非常停止・最小距離・LiDAR 追跡・縮退を持つ。
- 使い方の入口: `hamada-goto demo`(GPU なしの通し確認)、`hamada-goto parse "<指示>"`、`hamada-goto serve ...`(サーバー)、ROS ノード hamada_goto_ros。
- 使い方 8 種 + 追従 4 種の入出力例・失敗時の挙動: docs/GOTO_USECASES.md。構成・ネットワーク・障害時の表・安全: docs/GOTO_HYBRID.md。
- 守ること: 実機では人が見ていて非常停止が押せる状態でだけ。「ありません」は探した範囲での結果。顔認識・個人特定はしない。人の画像は保存しない。実インターネット越しの実測は未検証。
- 結果は GotoResult(status: arrived / reported / ask / not_found / refused / aborted / lost / timeout / error)。ask の question をユーザーに聞いて再指示する。
```
## 2. bootstrap のオプション(案)
- `./bootstrap.sh --with-goto`: 既存の setup に、goto の依存(numpy・PIL・pyyaml。rclpy は入れない)と docs/GOTO_*.md、`examples/goto_demo.sh` を足す。サーバー側は `hamada-goto serve` を `up` に追加(トークン生成まで)。
- `--profile client` では、ロボット側に ROS ノード(hamada_goto_ros)だけを入れる(VLM なし)。`--profile demo` では `hamada-goto demo` を通し稽古に含める。
- 既存の既定・しきい値・凍結物は変えない(追加のみ)。
