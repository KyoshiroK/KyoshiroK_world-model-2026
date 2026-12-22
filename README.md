# CardioWorld

東京大学松尾・岩澤研究室「世界モデル2026」自由課題。EchoNet-Dynamicの観測16フレームから将来のDINOv2特徴を予測し、履歴の内容・順序とEF推定への転用を評価した。

## 結果

- 公式TEST 1,277本：固定TransformerのMSEは0.447677、Persistenceは0.479998（6.73%削減）。
- VAL 50本での探索比較：0.1、0.2、0.4秒のすべてで、履歴平均MLPの3シード平均MSEがTransformerより低かった。MLPは独立TEST未評価。
- EF：予測特徴への置換による一貫したMAE改善は確認できなかった。

## 環境

Ubuntu 24.04 / WSL2、Python 3.12、NVIDIA GPU。実験時のログは PyTorch 2.14.1+cu126、OpenCV 5.1.0.95、NumPy 2.5.5。DINOv2 ViT-S/14は初回に公式PyTorch Hubから取得する。正確なDINOv2コミットは実験ログに未記録。

## 再現の順序

1. [EchoNet-Dynamic](https://echonet.github.io/dynamic/) の利用申請を行い、配布ZIPを展開する。ローカルでは `data/raw/EchoNet-Dynamic/FileList.csv` と `Videos/` を使用する。
2. 初回実験の特徴抽出、Transformer学習、公式TEST評価を行う。主要3工程を統合した再構成コードは `python scripts/reproduce_initial_forecast.py`。同梱版の実データでの再実行は未確認。既存の実験結果とは別の `results/reproduced_initial/` に出力する。ローカル出力は `data/processed/dinov2_exp200_{train,val}.npz` と `results/exp200_best_transformer.pt`。
3. 以下はUbuntuのプロジェクト内 `scripts/` に保存済みのファイルを使用する。上の特徴と重みはEF評価と履歴操作の入力になる。

```bash
python scripts/prepare_ef_features.py
python scripts/evaluate_ef_ridge.py
python scripts/evaluate_temporal_order.py
python scripts/evaluate_history_content.py
python scripts/evaluate_forecast_horizons.py
python scripts/compare_mean_history_mlp.py
```

複数予測時間の2スクリプトは元動画から特徴を取り直す。VALはエポックの選択にも使用するため、独立TESTの結果と分けて読む。

## GitHubに含めるもの

README、実験コード、比較図、報告書、公開用の集計表。元データ、動画別の特徴・ラベル・結果、重みは公開可否が確認できるまで手元で管理する。Gitの除外設定には少なくとも `data/`、`.venv/`、`__pycache__/`、`*.pt`、`*.npz`、`results/exp200_test_comparison.csv` を入れる。

## 左室面積予測の追加実験

公式TESTの共通対象1,092本・2,184注釈時点で、約0.2秒先の面積を比較した。PersistenceのMAEは357.61 px²、潜在Transformerは337.93、潜在MLPは340.47、直接リッジは309.41、直接MLPは298.99。直接回帰は同じTEST上の事後比較。各注釈時点と動画単位の対応を保持して評価した。

Ubuntuに保存済みの次のスクリプトを、提出フォルダの `scripts/` に配置する。このZIPに入っていないUbuntu側のスクリプトは、下記の既存プロジェクトから追加する。

```bash
python scripts/count_annotated_forecasts.py
python scripts/fit_annotated_area_probe.py
python scripts/evaluate_area_forecast_pilot.py
python scripts/compare_annotation_aligned_forecasts.py
python scripts/evaluate_annotation_aligned_test.py train
python scripts/evaluate_annotation_aligned_test.py test
python scripts/compare_direct_area_ridge.py
python scripts/compare_direct_area_mlp.py
```

`docs/` に報告書、`figures/` に主要図、`results/` に集計表を配置している。元動画、動画単位の明細、学習済み重みは同梱していない。必要な元データは各実行者が規約に従い取得する。

## 指定リポジトリへの登録

対象: https://github.com/KyoshiroK/KyoshiroK_world-model-2026

1. ZIPを展開し、既存リポジトリをクローンした作業フォルダに内容を配置する。既存のREADME等は差分を確認して統合する。
2. Ubuntu側のCardioWorldから、上のコマンドで使う既存の `scripts/*.py` をコピーする。データ、学習済み重み、動画単位の明細はコピー対象に含めない。
3. `git status --short` でファイルを確認し、提出用ブランチでコミットとpushを行う。GitHubへの認証と、公開範囲・授業指定ブランチの確認はリポジトリ所有者が行う。

```bash
git switch -c cardioworld-submission
git add README.md .gitignore docs figures results scripts
git diff --cached --stat
git commit -m "Add CardioWorld final project materials"
git push -u origin cardioworld-submission
```

初回予測の再構成コードは学習・評価手順を残したもので、保存済みの実験スクリプトや既報数値の完全な再現を保証するものではない。後続スクリプトはユーザーのUbuntuにあり、このZIPだけで全実験を実行する構成にはなっていない。
