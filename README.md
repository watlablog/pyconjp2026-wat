# 画像からスペクトログラムアートを作る Python サンプル

このリポジトリには、画像を音のスペクトログラムへ変換する4種類のサンプルコードが入っています。画像だけから音を作る基本的な方法から始めて、Griffin–Lim法、画像処理、既存のWAVファイルとの合成へ段階的に進みます。

各プログラムを実行すると、処理途中のグラフと32-bit FLOAT形式の `art.wav` が、それぞれの `process_XX` フォルダへ保存されます。

## 目次

- [フォルダ構成](#フォルダ構成)
- [4種類のコードの違い](#4種類のコードの違い)
- [実行環境の準備](#実行環境の準備)
- [定数を書き換える基本](#定数を書き換える基本)
- [00: 画像とランダム位相から1回の逆STFTで音を作る](#00-画像とランダム位相から1回の逆stftで音を作る)
- [01: Griffin–Lim法で位相を反復推定する](#01-griffinlim法で位相を反復推定する)
- [02: 画像処理を加えてからGriffin–Lim法を使う](#02-画像処理を加えてからgriffinlim法を使う)
- [03: 元のWAVへ画像スペクトログラムを埋め込む](#03-元のwavへ画像スペクトログラムを埋め込む)
- [spectrogram.py: WAVのスペクトログラムを表示する](#spectrogrampy-wavのスペクトログラムを表示する)
- [用語集](#用語集)
- [困ったときは](#困ったときは)

## フォルダ構成

主に使用するファイルは `src` フォルダにあります。

```text
.
├── README.md
└── src
    ├── 00_img2spectrogram.py
    ├── 01_img2spectrogram_griffinlim.py
    ├── 02_img2spectrogram_imgprocessing.py
    ├── 03_img2spectrogram_refwav.py
    ├── spectrogram.py
    ├── image
    │   └── cat.png
    ├── audio
    │   └── uguisu.wav
    ├── process_00
    ├── process_01
    ├── process_02
    └── process_03
```

- `image`: スペクトログラムアートに使う入力画像を置くフォルダです。
- `audio`: 03で参照する元のWAVファイルを置くフォルダです。
- `process_00`〜`process_03`: 各プログラムが工程画像と `art.wav` を保存するフォルダです。
- `spectrogram.py`: 指定したWAVのスペクトログラムを画面に表示する確認用プログラムです。

## 4種類のコードの違い

| ファイル | 入力 | 画像処理 | 初期位相 | 音声化の方法 |
|---|---|---|---|---|
| `00_img2spectrogram.py` | 画像 | グレースケール化 | ランダム | 逆STFTを1回 |
| `01_img2spectrogram_griffinlim.py` | 画像 | グレースケール化 | ランダム | Griffin–Lim法で反復 |
| `02_img2spectrogram_imgprocessing.py` | 画像 | ポスター化＋Blur＋Sobel | ランダム | Griffin–Lim法で反復 |
| `03_img2spectrogram_refwav.py` | 画像＋WAV | ON/OFF可能なポスター化とBlur＋Sobel | 元音声の位相 | 元音声と画像を合成してGriffin–Lim法で反復 |

初めて試す場合は、番号どおり00から順番に実行すると違いを理解しやすくなります。

## 実行環境の準備

### 1. 仮想環境を作る

仮想環境を使うと、このサンプルに必要なライブラリをほかのPython環境と分けて管理できます。

macOSまたはLinuxでは、リポジトリのルートで次を実行します。

```bash
python3 -m venv venv
source venv/bin/activate
```

Windowsのコマンドプロンプトでは、次を実行します。

```bat
py -m venv venv
venv\Scripts\activate
```

Windows PowerShellでは、仮想環境を作ったあと次のように有効化できます。

```powershell
.\venv\Scripts\Activate.ps1
```

コマンド行の先頭に `(venv)` と表示されれば、仮想環境が有効です。

### 2. 必要なライブラリをインストールする

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

コード内ではPillowを `PIL`、OpenCVを `cv2` という名前で読み込みます。`opencv-python-headless` は02と03の画像処理で使用します。OpenCV自身の画面表示機能は使わないため、GUI機能のない軽量版を採用しています。

### 3. プログラムを実行する

コマンドはリポジトリのルート、つまりこのREADMEがある場所で実行してください。例えば00は次のように実行します。

```bash
python src/00_img2spectrogram.py
```

実行中は工程ごとにグラフウィンドウが表示されます。表示されたウィンドウを閉じると、次の工程へ進みます。処理が止まったように見える場合は、グラフウィンドウがほかのウィンドウの後ろに隠れていないか確認してください。

同じプログラムをもう一度実行すると、対応する `process_XX` 内の同名ファイルは上書きされます。

## 定数を書き換える基本

各Pythonファイルの先頭には、動作を変更するための「定数」がまとめられています。定数は `IMAGE_PATH` や `FRAME_SIZE` のように大文字で書かれています。初心者の方は、まずこの定数部分だけを変更してください。

### パスを変更する

入力画像を `src/image/my_picture.png` に変更する例です。

```python
IMAGE_PATH = BASE_DIR / "image" / "my_picture.png"
```

`BASE_DIR` はPythonファイルがある `src` フォルダを表します。`/` は割り算ではなく、フォルダ名とファイル名を安全につなぐための記号です。

出力先を変更するときは、`PROCESS_DIR` と `OUTPUT_WAV_PATH` が同じフォルダを指すようにします。

```python
PROCESS_DIR = BASE_DIR / "my_process"
OUTPUT_WAV_PATH = PROCESS_DIR / "art.wav"
```

### 数値を変更する

```python
DURATION = 2.25
GRIFFIN_LIM_ITERATIONS = 10
FINAL_PEAK_DBFS = -1.0
```

- 整数は `10`、小数は `2.25` のように書きます。
- `GRIFFIN_LIM_ITERATIONS` を増やすと位相推定の回数が増えますが、処理時間も長くなります。
- `FINAL_PEAK_DBFS` は出力WAVの最大音量です。通常は `-1.0` のまま使用してください。`0.0` に近づけるほど音量が大きくなります。

### 範囲を変更する

03では、2つの数値を丸括弧で囲んだタプルで時間範囲と周波数範囲を指定します。

```python
ART_TIME_RANGE = (0.5, 2.0)
ART_FREQUENCY_RANGE = (8000.0, 20000.0)
```

最初の値が開始、2番目の値が終了です。開始値は終了値より小さくしてください。時間範囲は入力WAVの長さ以内、周波数範囲は `0 Hz` 以上かつサンプルレートの半分以下にする必要があります。48,000 HzのWAVで使える上限周波数は24,000 Hzです。

### ON/OFFを変更する

03の画像処理は `True` と `False` で切り替えます。先頭は必ず大文字です。

```python
ENABLE_POSTERIZATION = True
ENABLE_BLUR_SOBEL = False
```

- `True`: 処理を有効にします。
- `False`: 処理を無効にします。

### STFTの設定を変更する

```python
FRAME_SIZE = 2048
OVERLAP_PERCENT = 90
HOP_SIZE = round(FRAME_SIZE * (1.0 - OVERLAP_PERCENT / 100.0))
```

- `FRAME_SIZE` を大きくすると周波数を細かく分けやすくなりますが、時間方向の変化は粗くなります。
- `OVERLAP_PERCENT` を大きくすると時間方向のマスが増えますが、計算量も増えます。
- `HOP_SIZE` は上の2つから自動計算されます。通常は直接変更しません。

00〜02には次の定数もあります。

```python
SAMPLE_COUNT = round(SAMPLE_RATE * DURATION)
```

`SAMPLE_COUNT` はサンプルレートと長さから自動計算されるため、通常は直接変更しません。

### dBに関係する設定を区別する

- `FINAL_PEAK_DBFS`: 保存するWAV全体の最終的な最大音量です。
- `IMAGE_ATTENUATION_DB`: 03で画像スペクトログラムを元音声より何dB弱くするかを指定します。値を大きくすると画像の影響が弱くなります。
- `POSTER_ATTENUATION_DB`: Sobel輪郭と合成する背景画像を何dB弱くするかを指定します。
- `MIN_DISPLAY_DB`: グラフの表示下限です。音声計算そのものではなく、主に画像の色の見え方へ影響します。

## 00: 画像とランダム位相から1回の逆STFTで音を作る

対象ファイル: `src/00_img2spectrogram.py`

### 目的

画像の明暗を振幅スペクトログラムへ変換し、ランダムな位相を与えて1回だけ逆STFTを実行する、最も基本的な例です。黒い画素ほど大きな振幅、白い画素ほど小さな振幅になります。透明な画素の振幅は小さくなります。

Griffin–Lim法による反復補正をしないため、処理は速い一方、保存したWAVを再解析したスペクトログラムは目標画像から崩れやすくなります。

### 処理の流れ

1. 入力画像をグレースケール化し、0〜1の振幅へ変換します。
2. 画像をSTFTの時間bin数と周波数bin数へリサイズします。
3. すべてのbinへ固定seedのランダム位相を設定します。
4. 逆STFTを1回実行して波形を作ります。
5. 波形を-1 dBFSへ正規化し、`process_00/art.wav` に保存します。

### 実行方法

```bash
python src/00_img2spectrogram.py
```

### 主な定数

| 定数 | 初期値 | 意味 |
|---|---:|---|
| `IMAGE_PATH` | `image/cat.png` | 入力画像 |
| `SAMPLE_RATE` | `48000` | 出力WAVの1秒あたりのサンプル数 |
| `DURATION` | `2.25` | 出力WAVの長さ（秒） |
| `FRAME_SIZE` | `2048` | 1回のFFTで使うサンプル数 |
| `OVERLAP_PERCENT` | `90` | 隣り合うフレームの重なり率 |
| `PHASE_SEED` | `0` | ランダム位相を毎回同じにするseed |
| `FINAL_PEAK_DBFS` | `-1.0` | 保存WAVの最大音量 |
| `MIN_DISPLAY_DB` | `-20.0` | 振幅グラフの表示下限 |

`PHASE_SEED` を同じ値にしておけば、同じ画像と設定から毎回同じランダム位相が作られます。

### 生成結果

#### 1. 入力画像を振幅へ変換した結果

![00 入力画像の振幅](src/process_00/01_image_magnitude.png)

#### 2. 目標振幅スペクトログラム

画像の上端が高周波側、下端が低周波側になるように配置されています。

![00 目標振幅スペクトログラム](src/process_00/02_target_magnitude_spectrogram.png)

#### 3. ランダム位相

色は各binの位相を `-π`〜`π` で表しています。

![00 ランダム位相](src/process_00/03_random_phase_spectrogram.png)

#### 4. 保存したWAVの振幅スペクトログラム

1回の逆STFTで作った波形をWAVへ保存し、再びSTFTした結果です。

![00 出力振幅スペクトログラム](src/process_00/04_output_magnitude_spectrogram.png)

#### 5. 出力波形

![00 出力波形](src/process_00/05_output_waveform.png)

[00で生成したart.wavを開く](src/process_00/art.wav)

## 01: Griffin–Lim法で位相を反復推定する

対象ファイル: `src/01_img2spectrogram_griffinlim.py`

### 目的

00と同じように画像から目標振幅を作りますが、逆STFTとSTFTを繰り返すGriffin–Lim法で位相を更新します。初期位相はランダムです。反復することで、1回だけ逆STFTする00よりも、実際の波形から得られる振幅スペクトログラムを目標へ近づけます。

### 処理の流れ

1. 画像を振幅へ変換します。
2. `MIN_FREQUENCY`〜`MAX_FREQUENCY` の周波数範囲へ画像を配置します。
3. ランダム位相を初期値にします。
4. 目標振幅を固定し、Griffin–Lim法で位相を更新します。
5. 最終波形を-1 dBFSへ正規化して保存します。

### 実行方法

```bash
python src/01_img2spectrogram_griffinlim.py
```

### 主な定数

| 定数 | 初期値 | 意味 |
|---|---:|---|
| `MIN_FREQUENCY` | `0.0` | 画像を配置する最低周波数 |
| `MAX_FREQUENCY` | `24000.0` | 画像を配置する最高周波数 |
| `PHASE_SEED` | `0` | 初期ランダム位相のseed |
| `GRIFFIN_LIM_ITERATIONS` | `10` | 位相を更新する回数 |
| `FINAL_PEAK_DBFS` | `-1.0` | 保存WAVの最大音量 |

例えば高周波だけへ画像を配置したい場合は、次のように変更できます。

```python
MIN_FREQUENCY = 15000.0
MAX_FREQUENCY = 24000.0
```

48,000 Hzで出力する場合、`MAX_FREQUENCY` は24,000 Hz以下にしてください。

### 生成結果

#### 1. 入力画像を振幅へ変換した結果

![01 入力画像の振幅](src/process_01/01_image_magnitude.png)

#### 2. 目標振幅スペクトログラム

![01 目標振幅スペクトログラム](src/process_01/02_target_magnitude_spectrogram.png)

#### 3. Griffin–Lim法の初期ランダム位相

![01 初期ランダム位相](src/process_01/03_random_phase_spectrogram.png)

#### 4. Griffin–Lim法で生成したWAVの振幅スペクトログラム

![01 出力振幅スペクトログラム](src/process_01/04_output_magnitude_spectrogram.png)

#### 5. 出力波形

![01 出力波形](src/process_01/05_output_waveform.png)

[01で生成したart.wavを開く](src/process_01/art.wav)

## 02: 画像処理を加えてからGriffin–Lim法を使う

対象ファイル: `src/02_img2spectrogram_imgprocessing.py`

### 目的

画像をそのまま振幅へ変換するだけでなく、ポスター化で面を単純化し、Gaussian BlurとSobelフィルタで輪郭を抽出します。強い輪郭と、減衰させたポスター画像を合成してから、Griffin–Lim法で音声化します。

### 処理の流れ

1. 入力画像を反転グレースケールの振幅へ変換します。
2. 画像を少ない階調へポスター化します。
3. Blurで細かなノイズを抑え、Sobelフィルタで輪郭を取り出します。
4. Sobel輪郭と減衰したポスター画像をbinごとの最大値で合成します。
5. 合成画像から目標振幅を作り、ランダム位相からGriffin–Lim法を実行します。

### 実行方法

```bash
python src/02_img2spectrogram_imgprocessing.py
```

### 主な定数

| 定数 | 初期値 | 意味 |
|---|---:|---|
| `MIN_FREQUENCY` | `0.0` | 画像を配置する最低周波数 |
| `MAX_FREQUENCY` | `24000.0` | 画像を配置する最高周波数 |
| `POSTER_LEVELS` | `4` | ポスター化後の階調数 |
| `POSTER_ATTENUATION_DB` | `12.0` | 輪郭の背景にするポスター画像の減衰量 |
| `GAUSSIAN_KERNEL_SIZE` | `5` | Blurのカーネルサイズ |
| `SOBEL_KERNEL_SIZE` | `3` | Sobelフィルタのカーネルサイズ |
| `SOBEL_NORMALIZATION_PERCENTILE` | `99.0` | 強い外れ値を抑えて輪郭を正規化する基準 |
| `SOBEL_THRESHOLD` | `0.10` | この値より弱い輪郭を0にする閾値 |
| `GRIFFIN_LIM_ITERATIONS` | `10` | 位相を更新する回数 |

`POSTER_LEVELS` を小さくすると面が単純になります。`SOBEL_THRESHOLD` を大きくすると強い輪郭だけが残ります。Gaussianカーネルには通常、`3`、`5`、`7` のような正の奇数を使います。

02ではポスター化とBlur＋Sobelが常に適用されます。個別にON/OFFして比較したい場合は、03のフラグを使用してください。

### 生成結果

#### 1. 入力画像を振幅へ変換した結果

この図は加工前の基本的な画像振幅です。ポスター化と輪郭の効果は、次の目標振幅スペクトログラムへ反映されます。

![02 入力画像の振幅](src/process_02/01_image_magnitude.png)

#### 2. 画像処理後の目標振幅スペクトログラム

![02 目標振幅スペクトログラム](src/process_02/02_target_magnitude_spectrogram.png)

#### 3. Griffin–Lim法の初期ランダム位相

![02 初期ランダム位相](src/process_02/03_random_phase_spectrogram.png)

#### 4. Griffin–Lim法で生成したWAVの振幅スペクトログラム

![02 出力振幅スペクトログラム](src/process_02/04_output_magnitude_spectrogram.png)

#### 5. 出力波形

![02 出力波形](src/process_02/05_output_waveform.png)

[02で生成したart.wavを開く](src/process_02/art.wav)

## 03: 元のWAVへ画像スペクトログラムを埋め込む

対象ファイル: `src/03_img2spectrogram_refwav.py`

### 目的

`src/audio/uguisu.wav` の振幅スペクトログラムを残しながら、指定した時間・周波数範囲へ画像スペクトログラムを追加します。各binで元音声と画像の振幅を比較し、大きい方を目標振幅として採用します。そのため、画像を合成しても元音声の振幅を小さくしません。

Griffin–Lim法の初期位相にはランダム値ではなく元音声の位相を使います。ただし、反復中は指定範囲外を含むすべてのbinの位相が更新されるため、最終波形は元音声と完全には一致しません。

### 処理の流れ

1. 元のWAVを読み込み、STFTで振幅と位相へ分けます。
2. 設定したフラグに従って画像を加工します。
3. 画像を指定時間・周波数範囲のSTFT格子へリサイズします。
4. 画像最大振幅を元音声のSTFT最大振幅へ合わせ、`IMAGE_ATTENUATION_DB` だけ減衰します。
5. 各binで元音声と画像の大きい振幅を採用します。
6. 元音声の位相を初期値にしてGriffin–Lim法を実行します。
7. 入力と同じ長さ・サンプルレートのWAVを-1 dBFSへ正規化して保存します。

### 実行方法

```bash
python src/03_img2spectrogram_refwav.py
```

### 主な定数

| 定数 | 現在値 | 意味 |
|---|---:|---|
| `SOURCE_WAV_PATH` | `audio/uguisu.wav` | 元音声として使うWAV |
| `IMAGE_PATH` | `image/cat.png` | 埋め込む画像 |
| `ART_TIME_RANGE` | `(0.5, 2.0)` | 画像を配置する時間範囲（秒） |
| `ART_FREQUENCY_RANGE` | `(8000.0, 20000.0)` | 画像を配置する周波数範囲（Hz） |
| `IMAGE_ATTENUATION_DB` | `6.0` | 元音声の最大STFT振幅から画像を弱くする量 |
| `ENABLE_POSTERIZATION` | `True` | ポスター化のON/OFF |
| `ENABLE_BLUR_SOBEL` | `True` | Blur＋Sobel輪郭のON/OFF |
| `GRIFFIN_LIM_ITERATIONS` | `10` | 位相を更新する回数 |
| `FINAL_PEAK_DBFS` | `-1.0` | 保存WAVの最大音量 |

`IMAGE_ATTENUATION_DB = 0.0` では、画像の最大振幅と元音声の最大STFT振幅が一致します。現在の `6.0` では、画像の最大振幅がおよそ半分になります。値を大きくするほど、元音声に対する画像の影響が弱くなります。

画像処理フラグの組み合わせは次のとおりです。

| ポスター化 | Blur＋Sobel | 使用する画像振幅 |
|---|---|---|
| `False` | `False` | 元の反転グレースケール画像 |
| `True` | `False` | ポスター化した画像 |
| `False` | `True` | Sobel輪郭＋減衰した元画像 |
| `True` | `True` | Sobel輪郭＋減衰したポスター画像 |

別のWAVを使う場合は、ファイルを `src/audio` に置いて次のように変更します。

```python
SOURCE_WAV_PATH = BASE_DIR / "audio" / "my_audio.wav"
```

### 生成結果

#### 1. 設定した画像処理後の振幅画像

![03 画像処理後の振幅](src/process_03/01_image_magnitude.png)

#### 2. 元音声の振幅スペクトログラム

![03 元音声の振幅スペクトログラム](src/process_03/02_source_magnitude_spectrogram.png)

#### 3. 指定範囲へ配置した画像振幅スペクトログラム

元音声の最大STFT振幅を共通の0 dB基準として表示しています。

![03 画像振幅スペクトログラム](src/process_03/03_image_magnitude_spectrogram.png)

#### 4. 元音声と画像を合成した目標振幅スペクトログラム

各binで元音声と画像の大きい方を採用した結果です。

![03 合成後の目標振幅スペクトログラム](src/process_03/04_target_magnitude_spectrogram.png)

#### 5. 元音声から取得した初期位相

03ではランダム位相を使いません。

![03 元音声の位相](src/process_03/05_source_phase_spectrogram.png)

#### 6. Griffin–Lim法で生成したWAVの振幅スペクトログラム

![03 出力振幅スペクトログラム](src/process_03/06_output_magnitude_spectrogram.png)

#### 7. 出力波形

![03 出力波形](src/process_03/07_output_waveform.png)

[03で生成したart.wavを開く](src/process_03/art.wav)

## spectrogram.py: WAVのスペクトログラムを表示する

対象ファイル: `src/spectrogram.py`

`spectrogram.py` は、指定したWAVをSTFTして振幅スペクトログラムを画面に表示する確認用プログラムです。PNGやWAVは新しく保存しません。

### 入力WAVを指定する

現在は00の出力WAVを参照しています。

```python
INPUT_WAV_PATH = BASE_DIR / "process_00/art.wav"
```

01の出力へ変更する場合は、次のように書けます。

```python
INPUT_WAV_PATH = BASE_DIR / "process_01" / "art.wav"
```

同様に `process_02`、`process_03` も指定できます。元のうぐいす音声を表示する例は次のとおりです。

```python
INPUT_WAV_PATH = BASE_DIR / "audio" / "uguisu.wav"
```

### 実行方法

```bash
python src/spectrogram.py
```

グラフを閉じるとプログラムが終了します。

### 主な定数

| 定数 | 初期値 | 意味 |
|---|---:|---|
| `INPUT_WAV_PATH` | `process_00/art.wav` | 表示するWAV |
| `FRAME_SIZE` | `2048` | 1フレームのサンプル数 |
| `OVERLAP_PERCENT` | `90` | フレームの重なり率 |
| `MIN_DISPLAY_DB` | `-20.0` | 表示する相対dBの下限 |
| `SPECTROGRAM_CMAP` | `jet` | グラフのカラーマップ |

表示下限を広げる場合は、例えば次のように変更します。

```python
MIN_DISPLAY_DB = -60.0
```

色を変更する場合は、Matplotlibのカラーマップ名を指定します。

```python
SPECTROGRAM_CMAP = "viridis"
```

## 用語集

### サンプルレート

1秒間に音の振幅を何回記録するかを表す値です。48,000 Hzなら、1秒間に48,000個のサンプルがあります。

### FFTとSTFT

FFTは、音を周波数成分へ分解する計算です。STFTは短い時間ごとにFFTを繰り返し、横軸が時間、縦軸が周波数のスペクトログラムを作ります。

### フレーム

STFTで一度に処理する短い音声区間です。このサンプルでは `FRAME_SIZE = 2048` を使用しています。

### hop

次のフレームへ何サンプル進むかを表します。このコードでは `FRAME_SIZE` と `OVERLAP_PERCENT` から `HOP_SIZE` を計算します。

### オーバーラップ

隣り合うフレームを重ねる割合です。値を大きくすると時間方向の計算点が増えます。

### 振幅

各時間・周波数binに、その周波数成分がどれくらい強く含まれるかを表す値です。このサンプルでは画像の明暗を振幅へ対応させています。

### 位相

波の周期のどの位置にいるかを表す値です。同じ振幅スペクトログラムでも、位相が異なると時間波形や音の聞こえ方が変わります。

### dB

振幅の比を対数で表す単位です。このコードのスペクトログラム画像では、多くの場合、最大振幅を0 dBとした相対値を表示します。

### dBFS

デジタル音声で表現できる最大値を0 dBとする単位です。`FINAL_PEAK_DBFS = -1.0` は、最大値より1 dB小さい音量へ正規化する設定です。

### Griffin–Lim法

目標振幅を固定しながら、逆STFTとSTFTを繰り返して位相を推定する方法です。反復回数を増やすほど計算時間が長くなります。

## 困ったときは

### `ModuleNotFoundError` が表示される

仮想環境が有効になっているか確認し、必要なライブラリをインストールしてください。

```bash
python -m pip install -r requirements.txt
```

### `FileNotFoundError` が表示される

`IMAGE_PATH`、`SOURCE_WAV_PATH`、`INPUT_WAV_PATH` のフォルダ名とファイル名を確認してください。パスは各Pythonファイルがある `src` を基準にしています。

### 実行が途中で止まったように見える

工程ごとのグラフウィンドウを閉じるまで、プログラムは次へ進みません。画面の後ろにグラフが隠れていないか確認してください。

### 03で範囲エラーが表示される

- `ART_TIME_RANGE` がWAVの長さ以内か確認します。
- `ART_FREQUENCY_RANGE` が0 Hz以上、サンプルレートの半分以下か確認します。
- 開始値が終了値より小さいことを確認します。

### 処理に時間がかかる

`GRIFFIN_LIM_ITERATIONS`、`OVERLAP_PERCENT`、`FRAME_SIZE` を大きくすると計算量が増えます。まずは初期値のまま試してください。

### フォントに関する警告が表示される

コードは `Times New Roman` を指定しています。環境にフォントがない場合はMatplotlibが別のフォントを使うことがあります。グラフが表示できていれば、通常は処理結果へ影響しません。

### 生成した音を確認したい

各 `process_XX` フォルダの `art.wav` を音声プレーヤーで開いてください。音量が大きく感じる可能性があるため、最初は再生機器の音量を下げて確認することをおすすめします。
