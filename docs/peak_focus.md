# 孤立したピークの直前を補正するオフライン実験

短い44.1 kHzまたは48 kHz音源を対象とする。出力はチャンネル数を保持した2倍レートの浮動小数点WAV。新規ファイルに書き出す。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m scripts.development.peak_focus input.wav corrected.wav
```

既定では、凍結したrun17と研究用のcontrastを使う。nn側でレンダリングしたStage 1出力を使う場合は、入力と先頭が揃った2倍レートのWAVを渡す。サンプル数は検査するが、遅延や音量のずれは自動補正しない。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m scripts.development.peak_focus input.wav corrected.wav --contrast contrast_2x.wav
```

## リンギング削減優先の対称補正

`--ringing-first` で対称補正を選ぶ。従来のFocusとの比較を維持するため、オプションを省いた場合は従来の処理を使う。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m scripts.development.peak_focus input.wav symmetric.wav --ringing-first
```

![対称補正の前後の振動を同じ縦軸で比較](images/peak_symmetric.png)

赤紫が対称補正、緑がFocus、橙がContrast。左が全体、中央がピーク前、右がピーク後。Stage 2通過後の両側を同じ尺度で比較する。

| 入力 | 主ピーク保持率 | 直前の谷の深さの減少率 | 直前のエネルギー減少率 | 直後のエネルギー減少率 |
|---|---:|---:|---:|---:|
| 44.1 kHz | 91.79% | 41.6% | 43.9% | 44.0% |
| 48 kHz | 90.00% | 41.6% | 56.9% | 57.1% |

数値は単発のクリックについて、下記のFocusと同じ条件でContrastを基準に測定した。いずれもピーク位置の移動はない。44.1 kHzでは前後約0.1 msの小さな山が一部高くなる。合計エネルギーが減っても個々の振動がすべて小さくなるとは限らない。

- 補正の基底を時間反転したものと対にし、補正係数を左右対称にする。混合位相による遅延は導入しない。
- 補正帯域を10 kHz超から入力ナイキスト未満に広げ、単独イベントの中心で最大10%の振幅低下を許す。両側の最初の谷と0.2 ms以内のエネルギーを同じ重みで評価する。
- ピーク前後の競合ピークと実効値を調べ、両側で振動を減らせる量に補正を制限する。どちらかで逆効果になると予測すれば、そのイベントは補正しない。複数イベントの重なりやフレーム間の変動による影響は残り得る。

### 同じハイハット音源での比較

![Contrastを基準にしたFocusと対称補正の帯域別比較](images/peak_symmetric_bands.png)

緑はFocus、赤紫は対称補正。下記の試聴用ハイハットの同一のContrast出力を0 dBとし、各補正後の出力とのレベル差を1 kHz幅で集計した。左右で縦軸が異なる。対称補正による10〜20 kHzの変化は最大でも絶対値で0.0045 dB未満だった。96 kHz出力の21〜22 kHzでは約0.57 dB増加したが、元の帯域エネルギーは全体比で約−72 dBだった。楽曲全体の帯域平均と単発クリックの時間応答は別の指標である。

以降は従来のピーク保持優先モードについて示す。

## Focusの選択理由

主ピークの高さ、直前の谷、直後への振動の移動、遠方の残響を同時に比較した。従来のニューラル残差実験は直前の谷をより浅くできるが、主ピークも2.6〜2.7%低下した。今回は孤立インパルスの主ピークを99%以上残せた条件を選んだ。この数値は実験上の目安であり、聴覚の閾値や新しいリリース条件ではない。

## Focusの処理

1. 2倍出力に加える補正の係数を、入力系列ごとに一度だけ制約付き最適化で求める。実際のStage 2を通した16倍レートで、入力1サンプル分の主ローブを除いた直前0.2 msと最初の谷を重視する。直後のエネルギーと、0.2 ms以遠・0.5 ms以遠の両側のエネルギーを独立に制約する。
2. 入力の局所ピークについて、直前の実効値と前後の競合ピークに応じて補正を弱める。先頭と末尾の64サンプルは検出対象から除く。
3. 実際の2倍出力からStage 2通過後の直前波形を計算し、補正で振動が減る方向か確認する。主ピーク低下量と直前エネルギーから補正量に上限を設ける。
4. 全イベントを合成後、12 kHz以下と入力ナイキスト以上で残差がゼロになるよう、両端が滑らかな周波数窓を適用する。既存のCAPBとStage 2の係数は変更しない。

補正はファイル単位のFFTを使う。左右の判定は独立で、同時イベントの重なりや窓境界、ステレオ定位に対する保証はない。各イベントの制約は、任意の楽曲で全ピークの高さやエネルギーを保証するものではない。実音源で測る出力差には本来の音の変化も含まれる。主観的な優劣は未確認。リリース推奨モデルと通常の推論経路には適用しない。

## 波形比較

![孤立インパルス応答、直前の谷、主ピークの高さ](images/peak_focus.png)

上段が44.1 kHz、下段が48 kHzの入力。緑がFocus、橙がContrast、紫の破線が比較用ニューラル残差。青と灰はBesselとpolyphaseの参照波形。入力の振幅を1としており、出力のピークを個別に正規化していない。Besselの遅延も残した。

| 入力 | Focusの主ピーク保持率 | 直前の谷の深さの減少率 | 直前の振動エネルギー減少率 | 直後の振動エネルギー減少率 |
|---|---:|---:|---:|---:|
| 44.1 kHz | 99.13% | 7.2% | 11.8% | 5.7% |
| 48 kHz | 99.06% | 8.3% | 18.4% | 3.0% |

表はContrast比。Stage 2出力のピーク前後各0.2 msから中心の前後各入力1サンプルを除き、振幅の二乗和を計算した。既存の0.5 ms以遠のプリエコー評価とは別の診断指標である。

## 試聴音源の帯域別比較

![ステレオハイハットの1 kHz帯域ごとのレベル差](images/peak_focus_bands.png)

Freesound 863856（d_yonqui）の同一区間を使用した。元音源は44.1 kHzで、48 kHz系列にはリサンプリングして入力した。totton-audio-nn のコミット `a1077fe0` のContrastを使ったStage 1出力と、その出力にFocusを適用したものを、左右を合わせたRMSが一致するよう調整した。全区間のFFTの二乗振幅を左右で合計し、1 kHz単位でFocusとContrastのエネルギー比をdBに変換した。緑が増加、橙が減少。20 kHzを境に縦軸の目盛りが異なる。灰色の領域は入力ナイキスト以下に完全には収まらない帯域で、集計していない。

12〜20 kHzの各帯域の差は絶対値で0.004 dB未満。96 kHz出力の21〜22 kHzは約0.32 dB増えたが、元のContrastでの同帯域のエネルギーは全体比で約−72 dBだった。全区間の平均から瞬間的な変化や聴感上の鋭さの原因は特定できない。

## グラフの再生成

リポジトリのルートで実行する。試聴用のWAVは含めていない。波形図だけを生成するときは両方の `--pair` を省く。比較用ニューラル残差は合成クリックから再学習する。Focus自体の実行にこの学習は不要。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m scripts.development.plot_peak_focus \
  --output /tmp/peak-comparison \
  --pair 44k1-contrast.wav 44k1-focus.wav \
  --pair 48k-contrast.wav 48k-focus.wav
```

両方式を横に並べる場合は、同じ位置と長さで音量をそろえた3ファイルを入力する。各組の順序はContrast、Focus、対称補正。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m scripts.development.plot_peak_focus \
  --output /tmp/peak-comparison \
  --trio 44k1-contrast.wav 44k1-focus.wav 44k1-symmetric.wav \
  --trio 48k-contrast.wav 48k-focus.wav 48k-symmetric.wav
```

## Decay（オフライン実験）

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m scripts.development.peak_focus --decay input.wav decay.wav
```

`--contrast aligned.wav` で時間整合済みの2倍レート音声も指定できる。
`--ringing-first` とは排他。校正にはどちらの場合も run17 が必要。
ファイル全体で補正成分を10 kHz超、入力ナイキスト未満に制限する。

孤立インパルスの前後で、基準応答のゼロ交差から9個の振動区間を決める。
各区間の振幅を直前の区間の基準極値位置での補正後振幅の93.5%以下に制約する。
さらに200 µs以遠と500 µs以遠のエネルギーに上限を設ける。
対称な補正を使い、実入力ではピークの前後で許容できる小さい方の補正量を使う。

44.1 kHzでは直近の谷がSymmetricより深くなる一方、約100 µsでの再増大が解消する。
任意の音源で単調減衰を保証するものではない。48 kHzのピンクノイズ重畳試験では
補正前より直前のエネルギーが5.84%増える例があった。既定動作は変更しない。

![44.1 kHzの比較](images/peak_decay_44k1.png)
![48 kHzの比較](images/peak_decay_48k.png)
