# Multi IVF ベンチマーク結果

Multi-IVF には **multi probe**, **multi assign**, **multi index ensemble** 機能が実装されており、これらの有効性を検証するため、**search latency** と **search candidate count** (ANN index で取得したユニークベクトル数) を各条件下で計測した。
比較元の **Baseline** には、シンプルな IVF + multi probe と同等の構成になるようにするため、 multi assign および multi index ensemble の機能をオフにしたものを採用した。その Baseline と比べて最も改善幅の大きかったものを **Optimized** として採用した。

## 条件
- `Recall@10`, `Recall@100` = 0.95 を目指して `n_probe` を変化させ、 query latency と candidate count を計測した
- ぴったり Recall = 0.95 になることは稀なので、 0.95 を挟む2つの測定点を使い、n_probe、Latency、Candidate Countを線形補間した
- Latency については最初の500クエリをWarmupとして実行し、残り500クエリの平均値から算出した
- データセットは `google/wiki40b` からランダムに抽出した 1M 件 ( train: 999,000 件, test: 1,000 件 ) を使用した
- test データの埋め込み1,000件をクエリとして使用し、各クエリに対する正解近傍は train データ全件を対象とした Exact KNN 検索によって求めた
- 距離関数は cosine similarity を使用
- 埋め込みは `ibm-granite/granite-embedding-97m-multilingual-r2` で生成
	- 埋め込みの次元数は 384
- マシンスペックは以下：
	 - CPU: Ryzen 7 5800H
	 - Memory: 32GB
	 - GPU: NVIDIA GeForce GTX 1650 (Latency 計測時には不使用)
	 - OS: Ubuntu 24.04
- マルチスレッド機能はOFFにしてシングルスレッドで処理を実行し、LatencyとCandidate Countを計測した

### 計測内容
- testデータ 1000 件をクエリとして使い、Search Latency と Candidate Count を計測する
- Search Latency は以下の４種を計測する：
	- Total Latency: 以下を合計した値の平均
	- ANN Latency: ANN index を検索するのにかかった時間の平均
	- Gather Latency: ANN index の検索結果から該当する embedding を収集するためにかかった時間の平均
	- KNN Latency: 収集した embedding に対して Exact KNN を実行して Top-K を算出するためにかかった時間の平均
- Candidate Count
	- ANN index で絞り込んだベクトル数の平均（重複排除済み）
## 結論
- Latency は Baseline と比べて最大 54.6 % 削減できた
- Latency が最小になるパラメータにおいて、Candidate Count は Baseline と比べて 34.7 - 49.7 % 削減された
- multi assign 機能は Margin 方式よりも Top-N 方式のほうが効果的
- multi index ensemble 機能は Partition モードよりも Global モードのほうが効果的

以下、結論にいたるまでの実験内容およびそれぞれの結果について記述する。

## <u>multi assign のパラメータとその効果について</u>

本ライブラリの multi assign 機能関連のパラメータは2種類あり、 `n_assignments` と `assign_margin` がある。これらはベクトルデータを格納する際にどこまで遠いcentroidを割り当てるかを表す基準のパラメータであり、それぞれ以下のような役割を持つ: 

### `n_assignments`: 各ベクトルを類似度の高い順に何個のクラスタへ割り当てるかを指定するパラメータ

![[imgs/Pasted_image_2026-11-16_013734.png|600]]
<div align="center"><em>Fig. 1 n_assignments を使った Top-N 方式</em></div>

### `assign_margin`: 最も類似度の高い centroid との類似度差をどこまで許容し、追加の割り当て先に含めるかを決めるパラメータ

![[imgs/Pasted_image_2026-11-16_014740.png|600]]
<div align="center"><em>Fig. 2 assign_margin を使った Margin 方式</em></div>

つまり `n_assignments` を 3 にすれば、ベクトルデータに近い順にcentroidを3個割り当て、 `assign_margin` を 0.1 に設定すれば、最近傍centroid との similarity - 0.1 を満たす類似度の centroid すべてを割り当てるようになる。

これらは同時に使うこともできるがあまり複雑になると計測しづらいため、今回は別々に使って効果を検証する。
以降、前者を **Top-N** 方式、後者を **Margin** 方式と呼ぶことにする。

## <u>Top-N 方式のベンチマーク結果</u>
### パラメータ:
- `n_clusters = 999, 1998, 3996`
- `top_k = 10, 100`
- **`n_assignments = 1-12`**
- `assign_margin = 1.0` (margin 条件を無効化し、`n_assignments` を満たす centroid ならすべて追加する設定)
- `n_ensembles = 1`
- `ensemble_selection_method = partition`

### 結果
![[imgs/Pasted_image_20261108055415.png]]
<div align="center"><em>Fig. 3 n_assignments と各種 Search latency</em></div>

- Total latency （Fig. 3 左上↖）
  - 基本的に `n_assignments` が多いほうが良くなっているが、多すぎると逆効果になり始める傾向が見える
  - `n_assignments` = 5 ~ 7 あたりがベスト
  - `n_clusters` については多いほうが Total latency は小さくなっている
  - Total Latency のうち、もっとも占める割合が多いのは Gather latency
- ANN latency （Fig. 3 右上↗）
  - `n_assignments` による変化は見て取れない
  - `n_clusters` については多いほうが latency が大きい
- Gather latency （Fig. 3 左下↙）
  - Total Latency と同じで、`n_assignments` が5~7くらいで最善になっている
- KNN latency （Fig. 3 右下↘）
  - Total Latency と似たような傾向が見える

### 考察
#### ANN latency の変化について
- `n_clusters` が多いほど latency が大きくなるのは、ロジック的には理にかなっている（Query と Centroid の間の Exact KNN 計算量が増えるため）
#### Gather latency がU字型に推移する理由について
- ロジック的には gather latency は candidate count と`n_probe`に影響され、それらが増えるほど latency は大きくなる仕組みになっている
- 実際に計測してみると `n_assignments`が増えるほど candidate count は gather latency と同じくU字型に推移する傾向にあり、一方で`n_probe`は全体的に減る傾向がある (Fig. 4 参照)
- これらが相互に作用して gather latency 改善が頭打ちになったものと推察される

![[imgs/Pasted_image_20261108064836.png]]
<div align="center"><em>Fig. 4 n_assignments とcandidate count, n_probe</em></div>

#### KNN latency が `n_assignments` が大きいときに悪化する現象について
- ロジック的には KNN latency は candidate count に強く影響される
- `n_assignments` の大きい領域で candidate count が増える傾向が見て取れる (Fig. 4 参照) ので、これが原因と考えてよい

#### `n_assignments` を増やしすぎると Candidate count が逆に増える現象について
- ロジック的には、`n_assignments`が大きくなるほどより遠い centroid にまでデータが assign されるようになり、その分「ハズレ」のデータまで candidate に含まれやすくなる
- つまり、`n_assignments` にはデータセットや他のパラメータに応じた「適度な値」が存在するということになる

## <u>Margin 方式のベンチマーク結果</u>

### パラメータ:
- `n_clusters = 999, 1998, 3996`
- `top_k = 10, 100`
- **`assign_margin = 0.001-0.03`**
- **`n_assignments = 100`** (`assign_margin` を満たす centroid ならすべて追加する)
- `n_ensembles = 1`
- `ensemble_selection_method = partition`

### 結果:
![[imgs/Pasted_image_20261108070706.png]]
<div align="center"><em>Fig. 5 assign_margin と 各種検索 latency</em></div>

- Total latency と gather latency について
  - `assign_margin` を増やすほど latency は少なくなっているが、改善効果は徐々に逓減する
- ANN latency について
  - `assign_margin` の大小で特に傾向は見られない
- KNN latency について
  - `assign_margin` の大きな領域で逆に大きくなる傾向が顕著
- Top-N 方式と比べると Total latency の改善度合いは小さい

### 考察

#### `assign_margin` が大きい領域 で KNN の latency が大きくなる現象について
- ロジック的には、KNN latency が大きくなるとき  candidate count が大きくなっているはず
- 実際に確認すると、`assign_margin` が大きい領域では candidate count が大きくなっていた (Fig. 6) ので、これが直接的な原因と思われる
- ではなぜ`assign_margin` が大きくなると candidate count が増えるかというと、以下のような理由であると推察される
	 1. `assign_margin` が大きくなる
	 2. より遠くの centroid にデータを assign するようになる
	 3. その結果「ハズレ」のデータが増える
	 4. 同じ Recall@k を達成するために必要な candidate count も増える

![[imgs/Pasted_image_20261109164947.png]]
<div align="center"><em>Fig. 6 assign_margin と candidate count</em></div>

#### Top-N 方式と比べると改善の度合いが小さくなっている原因について

Margin 方式だとしきい値以内の centroid を全て登録するので、Top-N 方式と比べるとデータごとの assign 数にバラツキがでてしまい、無駄が多くなってしまうのが原因と考えられる。
なので、実際にどのくらいバラツキが出ているかを確認してみる。

##### candidate count について
- p50 は Top-N 方式 と Margin 方式 でほぼ同じくらいだが、mean と p95 は Margin 方式のほうが大きくなっている
- つまり、Margin 方式のほうがクエリごとの candidate count のバラツキが大きい

![[imgs/Pasted_image_20261108081403.png]]
<div align="center"><em>Fig. 7 assingment count と candidate count</em></div>

<small>※ X 軸の **Assignment Count Mean** は、1 ベクトルあたりの平均 assign 数（assign 先 centroid 数の平均）を表す。Top-N 方式では `n_assignments` に一致し、Margin 方式では実際の割り当て数から算出する。</small>

##### `n_probe`と`assigned data count`について
- `n_probe` はほとんどの領域において Top-N 方式のほうが少ない
	- 同じ `Recall@k=0.95` を実現するために必要な `n_probe` が少ないということは、Top-N 方式のほうが assign の効率が良いことを示唆している
- `assigned data count` のバラツキが明らかに Top-N 方式のほうが少ない
	- `assigned data count` とは、assignment count とは逆に、各centroidに割り当てられたデータの数の平均のことを表す。Fig. 8では、その標準偏差を比較している
	- Top-N 方式はこのバラツキが小さいので、  candidate count mean および p95、`n_probe` も小さくなるものと思われる

![[imgs/Pasted_image_20261108084515.png]]
<div align="center"><em>Fig. 8 Assignment count と n_probe, Assigned data count std</em></div>

### multi assign 機能のまとめ
- Top-N 方式と Margin 方式を比較すると Top-N 方式のほうが質の良い assignment を実現できる
- ２つの方式を混ぜて使うことは原理的に可能ではあるが、パラメータの調整が複雑になるため、本実験では今後 Top-N 方式のみ使うことにする

## <u>multi index ensemble のパラメータとその効果について</u>

multi index ensemble とは、複数の IVF partition を構築して ensemble することでより効率的に centroid を選べるようにする手法のことである。
本ライブラリが導入した multi index ensemble 手法には2種類あり、`partition` と `global` がある。
#### `partition` モード
- 各 partition 内で query に近い `n_probe` 個の centroid を評価し、最も近い centroid 群を持つ partition を1つ選ぶ
#### `global` モード
- partition の区別をせず、全 partition の centroid から query に近いものを `n_probe` 個選ぶ

これらのうち、まず `partition` で `n_ensembles` を 1 ~ 12 まで変化させて Latency と Candidate count のベンチマークを取る。

## `partition` モードのベンチマーク結果

### パラメータ:
- `n_clusters = 999, 1998, 3996`
- `top_k = 10, 100`
- `n_assignments = 5`
- `assign_margin = 1.0`
- **`n_ensembles = 1-12`**
- **`ensemble_selection_method = partition`**

### 結果:
- Total latency
  - `n_clusters` にもよるが、`n_ensembles` を大きくしすぎると Latency も増える傾向がみられる
- ANN latency
  - `n_ensembles` の増え方と一致している
- gather latency と KNN latency
  - `n_ensembles` が大きくなるほど改善する傾向があるが、効果は徐々に逓減している
- Candidate Count
  - `n_emsembles` が増えるほど減る傾向

![[imgs/Pasted_image_20261108093031.png]]
<div align="center"><em>Fig. 9 partition モードにおける n_ensembles と 各種 latency</em></div>

![[imgs/Pasted_image_20261108165419.png]]
<div align="center"><em>Fig. 10 partition モードにおける n_ensembles と Candidate Count</em></div>
### 考察

#### `n_ensembles` の増加に伴う Total Latency の悪化について
- 全体的には Gather Latency が支配的で、`n_ensembles` が大きくなるほど Latency は減っていく傾向がある
- ロジック的には Gather Latency は Candidate Count の大小に比例するようになっており、Fig 10 にあるように実際に Candidate Count の増減とほぼ一致している
- しかし、ANN Latency が`n_ensembles`の増加とともに一直線に増えるので、徐々に ANN Latency の影響も大きくなり、Total Latency の悪化につながっている
- つまり、Total Latency をさらに改善するためには ANN Latency の増加を抑える必要がある

#### ANN Latency が一直線に増える現象について
- ANN 処理のロジックは総 cluster 数（ `n_ensembles * n_clusters`）に比例して処理時間が増えるようになっているため、それが理由と思われる
- 実際、`n_ensembles * n_clusters` を Total Cluster Count としてX軸に設定し ANN Latency をプロットしなおすと以下のようになり、どの条件でもほぼ一致する

![[imgs/Pasted_image_20261108204605.png]]
<div align="center"><em>Fig. 11 partition モードにおける Total Cluster Count と ANN Latency</em></div>




## `global` モードのベンチマーク結果

### パラメータ:
- `n_clusters = 999, 1998, 3996`
- `top_k = 10, 100`
- `n_assignments = 5`
- `assign_margin = 1.0`
- **`n_ensembles = 1-12`**
- **`ensemble_selection_method = global`**

### 結果:
- 全体的な傾向は`partition`モードとほぼ同じ
- ただし、`global`モードのほうが latency および Candidate Count は改善している (Fig. 13、Fig. 14 参照)

![[imgs/Pasted_image_20261108174101.png]]
<div align="center"><em>Fig. 12 Global モードにおける n_ensembles と 各種 latency</em></div>

![[imgs/Pasted_image_20261109015211.png]]
<div align="center"><em>Fig. 13 Partition モードと Global モードの Total Latency 比較</em></div>

![[imgs/Pasted_image_20261109015218.png]]
<div align="center"><em>Fig. 14 Partition モードと Global モードの Candidate Count 比較</em></div>

### 考察
#### `global`のほうが Total Latency が改善する現象について
- Total Latency の内訳を確認してみると、ANN、Gather、KNNのすべてにおいて`partition`モードよりも`global`モードのほうが改善している (以下の３つのグラフ参照)
- ANN Latency の改善幅が他と比べて小さいのは、データ処理量(総centroids数)は同じでロジックがほぼ同じであることに起因すると思われる
- Gather および KNN Latency については、ロジック的には Candidate Count に比例して増減するものであり、Fig. 14 と見比べるとほぼ同じ増減傾向がみられるため、 Candidate Count の改善がそのまま Gather と KNN Latency の改善につながっているものと思われる

![[imgs/Pasted_image_20261109020524.png]]
<div align="center"><em>Fig. 15 Partition モードと Global モードの ANN Latency 比較</em></div>

![[imgs/Pasted_image_20261109020528.png]]
<div align="center"><em>Fig. 16 Partition モードと Global モードの Gather Latency 比較</em></div>

![[imgs/Pasted_image_20261109020533.png]]
<div align="center"><em>Fig. 17 Partition モードと Global モードの KNN Latency 比較</em></div>


### 要点
- `global` モードのほうが `partition` よりも latency, candidate count の両面で有利
- `n_clusters` は `999` よりも `3996` のほうが latency, candidate count の両面で有利

## <u>まとめ</u>

### Multi Assign 機能について
  - Margin 方式と Top-N 方式では Top-N 方式のほうが改善幅が大きい
  - `n_assignments` は大きければいいというものではなく、適度な値を設定するべき
### Multi Index Ensemble 機能について
- Partition モードと Global モードでは、Global モードのほうが改善幅が大きい
- ANN latency がネックになっているので、次はここを改善する必要がある
### Latency と Candidate Count をどれだけ改善できたか
- 計測方法：各`k`, `n_clusters`の組み合わせについて、`ensemble_method` `n_ensembles` `n_assignments` を変化させて最も Latency を削減できたパラメータを採用する
	- Baseline: `ensemble_method=partition` `n_ensembles=1` `n_assignments=1`
	- Optimized: `ensemble_method=global` `n_ensembles=1-12` `n_assignments=5`

- その結果、Latency は最大 **54.6 % 削減**できた
- 各最小 Latency において Candidate Count は **34.7 - 49.7 % 削減**されていた
- Multi Assign と Ensemble は Latency および Candidate Count の両方を削減する効果が確認できた


<div align="center"><em>Table 1: Baseline と Optimized の Latency, Candidate Count 比較</em></div>

|                                   | Latency(s) |           |          | Candidate Count |           |          |
| --------------------------------- | ----------:| ---------:| --------:| ---------------:| ---------:| --------:|
|                                   | Baseline   | Optimized | Red. (%) | Baseline        | Optimized | Red. (%) |
| Recall@10=0.95<br>n_clusters=999  | 0.0391     | 0.0194    | 50.4     | 33732           | 18918     | 43.9     |
| n_clusters=1998                   | 0.0281     | 0.0158    | 43.9     | 25053           | 14151     | 43.5     |
| n_clusters=3996                   | 0.0185     | 0.0138    | 25.5     | 18267           | 11920     | 34.7     |
| Recall@100=0.95<br>n_clusters=999 | 0.0421     | 0.0191    | 54.6     | 37691           | 18941     | 49.7     |
| n_clusters=1998                   | 0.0337     | 0.0159    | 52.9     | 29617           | 15337     | 48.2     |
| n_clusters=3996                   | 0.0263     | 0.0138    | 47.5     | 23447           | 12392     | 47.1     |


#### パラメータおよび結果の詳細
### Recall@10 = 0.95


<div align="center"><em>Table 2: Baseline と Optimized の パラメータおよび結果の詳細 (Recall@10 = 0.95)</em></div>

| n_clusters,<br>n_assignments,<br>n_ensembles,<br>method | Type      | nprobe (L/U) | Recall (L/U)  | Total Latency (s) (L/U) | Candidate Count (L/U) |
| ------------------------------------------------------- | --------- | ------------ | ------------- | ----------------------- | --------------------- |
| 999, 1, 1, partition                                    | Baseline  | 33/34        | 0.9496/0.9510 | 0.03937/0.03851         | 33449/34439           |
| 999, 5, 6,   global                                     | Optimized | 9/10         | 0.9497/0.9536 | 0.01923/0.02124         | 18808/20233           |
| 1998, 1, 1, partition                                   | Baseline  | 48/49        | 0.9494/0.9508 | 0.02781/0.02850         | 24837/25342           |
| 1998, 5, 6, global                                      | Optimized | 14/15        | 0.9475/0.9503 | 0.01516/0.01585         | 13524/14226           |
| 3996, 1, 1, partition                                   | Baseline  | 69/70        | 0.9499/0.9507 | 0.01845/0.01885         | 18235/18490           |
| 3996, 5, 4, global                                      | Optimized | 22/23        | 0.9493/0.9507 | 0.01366/0.01389         | 11720/12120           |
※ L/U は線形補間に使用した Lower / Upper の測定点を表す。
### Recall@100 = 0.95


<div align="center"><em>Table 3: Baseline と Optimized の パラメータおよび結果の詳細 (Recall@100 = 0.95)</em></div>

| n_clusters,<br>n_assignments,<br>n_ensembles,<br>method | Type      | nprobe (L/U) | Recall (L/U)  | Total Latency (s) (L/U) | Candidate Count (L/U) |
| ------------------------------------------------------- | --------- | ------------ | ------------- | ----------------------- | --------------------- |
| 999, 1, 1, partition                                    | Baseline  | 37/38        | 0.9496/0.9511 | 0.04184/0.04270         | 37401/38397           |
| 999, 5, 6,   global                                     | Optimized | 9/10         | 0.9495/0.9550 | 0.01896/0.02059         | 18808/20233           |
| 1998, 1, 1, partition                                   | Baseline  | 57/58        | 0.9496/0.9505 | 0.03350/0.03406         | 29407/29923           |
| 1998, 5, 4, global                                      | Optimized | 13/14        | 0.9471/0.9504 | 0.01543/0.01596         | 14604/15430           |
| 3996, 1, 1, partition                                   | Baseline  | 89/90        | 0.9498/0.9505 | 0.02629/0.02619         | 23380/23640           |
| 3996, 5, 3, global                                      | Optimized | 20/21        | 0.9484/0.9508 | 0.01351/0.01391         | 12074/12547           |


## 今後の展開
- データセットやLLMモデルを変えて同様に計測する
- ANN の latency を改善する
- multi assign の質を向上させる（[RAIRS (Yang & Chen, SIGMOD 2026)](https://arxiv.org/pdf/2601.07183)）
