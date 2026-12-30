# Smear routing と apodizing mid（run18）

2026-12-30。run17 の controller を再学習せずに、時間軸の滲み（リンギングの尾）を減らした記録です。
実装は `src/totton_audio_de_mirroring/models/smear_routing.py` と prototype profile
`v6_sharp1023_midapod18k21`（44.1 kHz 入力）/ `v6_sharp1023_midapod18k22`（48 kHz 入力）です。

## 動機

ゲートの probe は帯域制限していない、サンプル格子上の矩形・step・impulse です。この入力では gentle の
鏡像が一瞬だけ帯域を広げて尾を消します（impulse の尾 `-59 dB`、sharp は `-23 dB`）。

録音素材は違います。マスタリング時の急峻な low-pass が、帯域端（20〜22 kHz）のリンギングを既に
サンプルへ焼き込んでいます。帯域制限した格子外の impulse を入れると、gentle の尾は `-29〜-37 dB` まで
後退し、run17 の flat mid（20 kHz まで平坦）は全時間帯で sharp と 0〜3 dB しか違いません。
録音素材で run17 の滲みを減らしているのは鏡像ではなく、gentle の高域減衰（10 kHz `-1.6 dB`、
16 kHz `-5.1 dB`、20 kHz `-10.1 dB`）です。

滲みを時間帯で分けると、必要な対策が違います。

| 時間帯 | 原因 | 効く対策 | 16〜20 kHz の代償 |
|---|---|---|---:|
| 遠い尾（イベントから 1〜5 ms） | 帯域端に集中した焼き込みリンギング | 帯域端だけを落とす（apodizing） | 約 `1 dB` |
| 直近（0.1〜0.3 ms）と step の跳ね | エッジ自体の帯域制限 | 広い帯域をなだらかに落とす（gentle） | `7 dB` |

run17 は両方を gentle で受けていたので、遠い尾に対して高域を払い過ぎていました。

## 変更点

### 1. mid を apodizing にする

| 入力 | mid（Kaiser 80 dB） | taps（2x レート） |
|---|---|---:|
| 44.1 kHz | 18 kHz まで平坦、21 kHz で阻止 | 149 |
| 48 kHz | 18 kHz まで平坦、22 kHz で阻止 | 123 |

16 kHz 以下は `0.01 dB` 以内で平坦、阻止域は `-75 dB` 以下なので鏡像は出しません。48 kHz を 22 kHz 阻止に
したのは、21 kHz 阻止（163 taps）だと格子上 impulse の pre-echo が 44.1 kHz 側を上回り、release quality の
系列間検査（48 kHz ≤ 44.1 kHz）を満たさないためです。

### 2. 補間後の重みにサンプル単位の規則を掛ける

controller のフレーム重み（transient dwell 射影済み）を出力レートへ線形補間したあと、次の 4 規則を
この順に適用します。質量は prototype 間で移すだけなので、重みは常に凸のままです。

1. **孤立イベントは mid → gentle。** 前後 ±10 ms のイベント密度が低い場所で、gentle 重みが
   `0.2〜0.4`（48 kHz は `0.15〜0.35`）を超える分だけ mid を gentle へ渡します。
2. **密な高域テクスチャは gentle → mid。** 直前 5 ms のイベント密度が高く、4 kHz 以上のエネルギー比が
   大きい区間（シンバルの胴鳴りなど）です。過去だけを数えるので、テクスチャの最初のエッジは孤立として
   gentle を保ちます。
3. **gentle は芯だけに残す。** 波形の傾きが局所最大（前後 ±20 ms の最大の 25 % 以上）になる点の
   ±0.8 ms だけ gentle を保ち、外側は mid へ渡します。
4. **gentle の周囲は sharp → mid。** gentle が動いている点の ±1.5 ms は sharp を mid にして、イベントの
   前から apodizing が効いているようにします。

規則の定数は checkpoint の `smear_routing` に保存されます。設定がない checkpoint では無効で、
run17 以前の出力は bit 一致のまま変わりません。

## 学習なしで作った理由と方法

`scripts/derive_capb_checkpoint.py` は、既存 checkpoint の controller 重みを bit 一致で引き継ぎ、
prototype profile と `smear_routing` だけを差し替えます。元 checkpoint の SHA-256 を `derived_from` に
記録します。

```bash
uv run python scripts/derive_capb_checkpoint.py \
  --source data/checkpoints/capb/run17_transient_dwell_20260922_44k1/capb_best.pt \
  --prototype-profile v6_sharp1023_midapod18k21 --smear-routing \
  --output data/checkpoints/capb/run18_smear_routing_20261230_44k1/capb_best.pt

uv run python scripts/derive_capb_checkpoint.py \
  --source data/checkpoints/capb_48k/run17_transient_dwell_20260922_48k/capb_best.pt \
  --prototype-profile v6_sharp1023_midapod18k22 --smear-routing \
  --isolated-gentle-range 0.15 0.35 \
  --output data/checkpoints/capb_48k/run18_smear_routing_20261230_48k/capb_best.pt
```

## 結果

ゲート（spec 7、probe manifest と閾値は不変）は両系列とも CPU・strict-FP32 CUDA で全通過です。

| 指標（44.1 kHz / 48 kHz） | run17 | run18 |
|---|---:|---:|
| G1 最悪行の余裕 | `61.0 %` / `61.3 %` | `61.0 %` / `56.7 %` |
| G2 最悪行の余裕 | `59.1 %` / `61.3 %` | `59.1 %` / `61.3 %` |
| G2b impulse pre-echo（上限 `2.5e-7`） | `4.6e-11` / `4.0e-11` | `2.0e-9` / `1.2e-10` |
| G5 impulse 列利得誤差（上限 `0.5 dB`） | `0.166` / `0.162 dB` | `0.344` / `0.394 dB` |
| G3 最悪 | `-133.1` / `-133.5 dB` | `-129.5` / `-130.0 dB` |
| SMPTE IMD | `-137.5` / `-138.2 dB` | `-137.4` / `-137.9 dB` |
| 64 位相 worst | `-37.1` / `-37.4 dB` | `-19.0` / `-28.5 dB` |
| release quality（系列間） | PASS | PASS |

帯域制限した格子外イベント（Stage 2 通過後、16x 出力。定義は
`reports/release/run18_smear_routing_20261230/selection/smear_metrics.json`）:

| 指標（44.1 kHz / 48 kHz） | run17 | run18 |
|---|---:|---:|
| impulse の尾、前 1〜5 ms | `-49.2` / `-48.1 dB` | `-67.1` / `-55.2 dB` |
| impulse の尾、前 0.3〜1 ms | `-37.1` / `-35.7 dB` | `-38.0` / `-40.1 dB` |
| impulse の尾、前 0.1〜0.3 ms | `-27.8` / `-26.3 dB` | `-28.6` / `-30.4 dB` |
| step オーバーシュート | `3.8 %` / `3.5 %` | `3.8 %` / `3.5 %` |
| ノイズバースト立ち上がり前 1〜5 ms | `-38.7` / `-49.1 dB` | `-72.2` / `-79.6 dB` |
| 同 0.1〜1 ms | `-20.6` / `-30.1 dB` | `-23.3` / `-28.4 dB` |

実録音の 16〜20 kHz（sharp 単体比、Stage 1 出力）:

| 素材 | run17（44.1 / 48） | run18（44.1 / 48） |
|---|---:|---:|
| hi-hat shuffle 863823 | `-2.80` / `-2.66 dB` | `-2.25` / `-2.06 dB` |
| among-us hihat 863856 | `-1.34` / `-1.16 dB` | `-0.37` / `-0.36 dB` |
| foley drum 864855 | `-1.23` / `-1.17 dB` | `-0.82` / `-0.71 dB` |
| pop beat 684120 | `-0.44` / `-0.69 dB` | `-0.35` / `-0.45 dB` |

## 代償と未確認

- **格子上の impulse では後退します。** flat mid より長い apodizing mid が芯の外を受けるため、G2b の
  pre-echo は 44.1 kHz で `4.6e-11` → `2.0e-9` です（上限に対する余裕は `99.2 %`）。デジタル生成の
  クリックのように帯域制限されていない素材では、run17 のほうが尾が短くなります。
- **G5 の余裕が減ります。** 孤立イベントで gentle へ寄せるため、impulse 列の利得誤差は
  `0.17` → `0.34 / 0.39 dB` です。孤立イベントを全量 gentle にすると 48 kHz が G5 不合格（`0.526 dB`）に
  なるので、これ以上は寄せられません。
- **64 位相の余裕が減ります。** worst は `-37` → `-19.0 / -28.5 dB` です（負の値が合格側）。
- **48 kHz のバースト直前 0.1〜1 ms は `1.7 dB` 悪化します。**
- **19 kHz より上は apodizing 区間で落ちます。** mid は 19 kHz で `-1.7 / -0.7 dB`、20 kHz で
  `-15.2 / -6.0 dB`（44.1 / 48 kHz 入力）です。G4 の平坦性は定常信号で測るので sharp が受け、
  変化しません。
- **滲みの数値は帯域制限の前提に依存します。** 通過端 20・21 kHz、遷移 1 kHz の急峻な mastering filter を
  仮定しました。緩い filter の素材では焼き込みが少なく、効き幅は小さくなります。48 kHz 素材の帯域端は
  通常もっと高いので、48 kHz の値は 44.1 kHz ほど代表的ではありません。
- **試聴はしていません。** 可聴の改善は主張しません。run17 の ABX では sharp 単体と CAPB が識別不能
  でした。
- **規則は非因果です。** 傾きの正規化に前後 20 ms の最大を使います。オフライン処理と hop 単位の
  OLA では問題になりませんが、hop 境界をまたぐ挙動は robustness の OLA 行（`-18.8 / -33.8 dB`）でしか
  確認していません。
- **controller ONNX の契約が変わります。** `smear_routing` が有効な checkpoint では、controller ONNX は
  フレーム重みではなく出力サンプルごとの重みを返します（metadata の
  `controller_weight_layout = batch,prototype,output_sample`）。外部の FIR 実装は補間せずにそのまま
  ブレンドする必要があります。
- **移動平均は累積和で計算します。** 規則の窓は 10〜20 ms（数百〜千数百サンプル）あり、pooling で
  実装すると CPU では「長さ × 窓」の計算量になります。当初の export は Jetson Orin Nano の CPU で
  0.45 秒の hop に 520〜590 ms かかり、実時間に収まりませんでした。float64 の累積和の差に置き換えた
  結果、x86 の 1 スレッドで同じ hop の controller が `36.6 → 5.5 ms` になりました。合成 probe の出力は
  ビット一致、実録音での差は `-150 dB` で、G1〜G9 は CPU / CUDA とも通過します（CUDA の gate report は
  置き換え前と同一、CPU は相対 `2e-6` 以内の差）。
- **`routing/` の診断と README の routing 図は、実際に使う重みを読みます。** 出力サンプル単位の重み
  （`CAPB.blend_weights()`）をフレームごとに平均した値で、`evaluation/routing_analysis.py` の
  `applied_blend_weights()` が返します。smear routing のない checkpoint では従来と同じ値になります。
- **学習はしていません。** 規則のしきい値は合成 probe と録音 4 本で決めました。

## 経緯

Issue #179 の超高域生成（線形 FIR、位相整合した非線形生成）はどちらも不採用でした。その検証で
「録音素材の滲みは帯域端に焼き込まれている」ことが分かり、帯域内で落とす方向へ切り替えたものです。
探索の記録は worktree `exp-issue-179-uhf-correction` の `reports/experiments/` にあります（未追跡）。
