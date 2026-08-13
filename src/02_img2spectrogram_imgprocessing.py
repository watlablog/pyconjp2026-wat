from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import signal
from scipy.io import wavfile


# 入出力先: 入力画像と、生成するWAV・工程図の保存先を指定する。
BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "image" / "cat.png"
PROCESS_DIR = BASE_DIR / "process_02"
OUTPUT_WAV_PATH = PROCESS_DIR / "art.wav"

# 音声・STFT: 音声の長さと、画像を割り当てる時間・周波数binを決める。
SAMPLE_RATE = 48000
DURATION = 2.25
SAMPLE_COUNT = round(SAMPLE_RATE * DURATION)
FRAME_SIZE = 2048
OVERLAP_PERCENT = 90
HOP_SIZE = round(FRAME_SIZE * (1.0 - OVERLAP_PERCENT / 100.0))

# 画像配置: 加工した画像を配置する周波数帯域を決める。
MIN_FREQUENCY = 0.0
MAX_FREQUENCY = 24000.0

# ポスター化: 階調数と背景面の減衰量を決める。
POSTER_LEVELS = 4
POSTER_ATTENUATION_DB = 12.0

# Sobel輪郭検出: 平滑化、勾配、正規化、閾値処理の条件を決める。
GAUSSIAN_KERNEL_SIZE = 5
SOBEL_KERNEL_SIZE = 3
SOBEL_NORMALIZATION_PERCENTILE = 99.0
SOBEL_THRESHOLD = 0.10

# 位相推定: 初期位相のseedとGriffin–Lim法の反復回数を決める。
PHASE_SEED = 0
GRIFFIN_LIM_ITERATIONS = 10

# 音量: 出力WAVのピーク音量を決める。
FINAL_PEAK_DBFS = -1.0

# 描画: スペクトログラムの表示レンジ、サイズ、解像度、配色を決める。
MIN_DISPLAY_DB = -20.0
PLOT_DPI = 150
SPECTROGRAM_FIGURE_WIDTH = 5.0
SPECTROGRAM_CMAP = "jet"
COLORBAR_WIDTH_RATIO = 0.05
COLORBAR_PADDING_RATIO = 0.05

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    }
)


def process_image(image):
    """元画像の振幅と、ポスター面にSobel輪郭を合成した振幅を作る。"""

    rgba = np.array(image.convert("RGBA"), dtype=np.uint8)
    grayscale = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY)
    alpha = rgba[..., 3].astype(np.float64) / 255.0
    inverted_brightness = 1.0 - grayscale.astype(np.float64) / 255.0

    # 黒を1、白を0にして、透明度を振幅へ反映する。
    image_magnitude = inverted_brightness * alpha
    image_magnitude /= image_magnitude.max()

    # 反転輝度を0、1/3、2/3、1の4階調へ丸める。
    posterized_magnitude = np.round(
        inverted_brightness * (POSTER_LEVELS - 1)
    ) / (POSTER_LEVELS - 1)
    posterized_magnitude *= alpha
    posterized_magnitude /= posterized_magnitude.max()

    # 画像の細かなノイズを抑えてからSobel勾配を計算する。
    gaussian_kernel = (GAUSSIAN_KERNEL_SIZE, GAUSSIAN_KERNEL_SIZE)
    blurred = cv2.GaussianBlur(grayscale, gaussian_kernel, 0)
    gradient_x = cv2.Sobel(
        blurred,
        cv2.CV_64F,
        1,
        0,
        ksize=SOBEL_KERNEL_SIZE,
    )
    gradient_y = cv2.Sobel(
        blurred,
        cv2.CV_64F,
        0,
        1,
        ksize=SOBEL_KERNEL_SIZE,
    )
    sobel_magnitude = np.hypot(gradient_x, gradient_y)

    # 外れ値を抑えて0〜1へ正規化し、微小な輪郭を除外する。
    nonzero_edges = sobel_magnitude[sobel_magnitude > 0.0]
    normalization_value = np.percentile(
        nonzero_edges,
        SOBEL_NORMALIZATION_PERCENTILE,
    )
    sobel_magnitude = np.clip(
        sobel_magnitude / normalization_value,
        0.0,
        1.0,
    )
    sobel_magnitude[sobel_magnitude < SOBEL_THRESHOLD] = 0.0
    sobel_magnitude *= alpha
    sobel_magnitude /= sobel_magnitude.max()

    # Sobel輪郭を0 dBに保ち、減衰したポスター面を背景にする。
    poster_gain = 10.0 ** (-POSTER_ATTENUATION_DB / 20.0)
    attenuated_poster = posterized_magnitude * poster_gain
    composited_magnitude = np.maximum(sobel_magnitude, attenuated_poster)
    return image_magnitude, composited_magnitude


def magnitude_to_db(magnitude):
    """最大振幅を0 dBとして、表示用のdB行列へ変換する。"""

    reference = magnitude.max()
    minimum_magnitude = reference * 10.0 ** (MIN_DISPLAY_DB / 20.0)
    clipped_magnitude = np.maximum(magnitude, minimum_magnitude)
    return 20.0 * np.log10(clipped_magnitude / reference)


def create_stft(sample_rate):
    """共通設定のShortTimeFFTを作る。"""

    return signal.ShortTimeFFT.from_window(
        "hann",
        sample_rate,
        nperseg=FRAME_SIZE,
        noverlap=FRAME_SIZE - HOP_SIZE,
        symmetric_win=False,
        fft_mode="onesided2X",
        mfft=FRAME_SIZE,
        scale_to="magnitude",
    )


def calculate_magnitude_spectrogram(samples, sample_rate):
    """音声から時間軸、周波数軸、相対dBスペクトログラムを作る。"""

    stft = create_stft(sample_rate)
    times = stft.t(samples.size)
    frequencies = stft.f
    magnitude = np.abs(stft.stft(samples))
    return times, frequencies, magnitude_to_db(magnitude)


def save_and_show(fig, filename, dpi=PLOT_DPI):
    """図をprocessフォルダへ保存し、閉じるまで表示する。"""

    output_path = PROCESS_DIR / filename
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    print(f"saved: {output_path}")
    plt.show()
    plt.close(fig)


def add_height_matched_colorbar(fig, axis, plotted_image, label):
    """グラフ本体と上下端が揃うカラーバーを追加する。"""

    colorbar_axis = axis.inset_axes(
        [
            1.0 + COLORBAR_PADDING_RATIO,
            0.0,
            COLORBAR_WIDTH_RATIO,
            1.0,
        ],
        transform=axis.transAxes,
    )
    colorbar = fig.colorbar(plotted_image, cax=colorbar_axis)
    colorbar.set_label(label)


def create_image_figure(values, colorbar_label):
    """画像座標の振幅行列を描画する。"""

    fig, axis = plt.subplots(figsize=(5, 6), constrained_layout=True)
    plotted_image = axis.imshow(
        values,
        origin="upper",
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    axis.set(
        xlabel="Image x [pixel]",
        ylabel="Image y [pixel]",
    )
    add_height_matched_colorbar(fig, axis, plotted_image, colorbar_label)
    return fig


def create_spectrogram_figure(
    times,
    frequencies,
    values,
    colorbar_label,
    vmin,
    vmax,
    image_height_to_width_ratio,
):
    """時間×周波数の配列を元画像に近いアスペクト比で描画する。"""

    figure_height = SPECTROGRAM_FIGURE_WIDTH * image_height_to_width_ratio
    fig, axis = plt.subplots(
        figsize=(SPECTROGRAM_FIGURE_WIDTH, figure_height),
        constrained_layout=True,
    )
    plotted_image = axis.pcolormesh(
        times,
        frequencies,
        values,
        shading="auto",
        cmap=SPECTROGRAM_CMAP,
        vmin=vmin,
        vmax=vmax,
    )
    axis.set(
        xlabel="Time [s]",
        ylabel="Frequency [Hz]",
        xlim=(0.0, DURATION),
        ylim=(0.0, SAMPLE_RATE / 2.0),
    )
    axis.set_box_aspect(image_height_to_width_ratio)
    add_height_matched_colorbar(fig, axis, plotted_image, colorbar_label)
    return fig


def main():
    PROCESS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 元画像をポスター化し、Sobel輪郭と合成する。
    with Image.open(IMAGE_PATH) as image:
        image_magnitude, composited_magnitude = process_image(image)
    image_height_to_width_ratio = image_magnitude.shape[0] / image_magnitude.shape[1]

    fig = create_image_figure(image_magnitude, "Normalized magnitude")
    save_and_show(fig, "01_image_magnitude.png")

    # 2. 2048点・90%オーバーラップでSTFTの時間・周波数binを決める。
    stft = create_stft(SAMPLE_RATE)
    times = stft.t(SAMPLE_COUNT)
    frequencies = stft.f
    print(len(times), len(frequencies))

    # 画像上端を高周波側へ向け、合成画像を指定周波数帯域へ配置する。
    frequency_oriented_image = np.flipud(composited_magnitude)
    frequency_mask = (frequencies >= MIN_FREQUENCY) & (
        frequencies <= MAX_FREQUENCY
    )
    resized_magnitude = np.array(
        Image.fromarray(frequency_oriented_image.astype(np.float32)).resize(
            (times.size, np.count_nonzero(frequency_mask)),
            Image.Resampling.BILINEAR,
        ),
        dtype=np.float64,
    )
    target_magnitude = np.zeros((frequencies.size, times.size))
    target_magnitude[frequency_mask] = resized_magnitude
    target_magnitude /= target_magnitude.max()

    target_magnitude_db = magnitude_to_db(target_magnitude)
    fig = create_spectrogram_figure(
        times,
        frequencies,
        target_magnitude_db,
        "Relative magnitude [dB]",
        MIN_DISPLAY_DB,
        0.0,
        image_height_to_width_ratio,
    )
    save_and_show(fig, "02_target_magnitude_spectrogram.png")

    # 3. 全binへ固定seedのランダム位相を与える。
    phase = np.random.default_rng(PHASE_SEED).uniform(
        -np.pi,
        np.pi,
        size=target_magnitude.shape,
    )
    fig = create_spectrogram_figure(
        times,
        frequencies,
        phase,
        "Phase [rad]",
        -np.pi,
        np.pi,
        image_height_to_width_ratio,
    )
    save_and_show(fig, "03_random_phase_spectrogram.png")

    # 4. 目標振幅を固定し、Griffin–Lim法で位相を設定回数更新する。
    for iteration in range(1, GRIFFIN_LIM_ITERATIONS + 1):
        spectrogram = target_magnitude * np.exp(1j * phase)
        output_samples = stft.istft(spectrogram, k1=SAMPLE_COUNT)
        estimated_spectrogram = stft.stft(output_samples)
        estimated_magnitude = np.abs(estimated_spectrogram)
        phase = np.angle(estimated_spectrogram)

        if iteration == 1 or iteration % 10 == 0:
            magnitude_error = (
                np.linalg.norm(estimated_magnitude - target_magnitude)
                / np.linalg.norm(target_magnitude)
            )
            print(
                f"iteration {iteration:2d}: "
                f"relative magnitude error = {magnitude_error:.6f}"
            )

    # 波形を-1 dBFSへ正規化し、32-bit FLOAT WAVで保存する。
    target_peak = 10.0 ** (FINAL_PEAK_DBFS / 20.0)
    output_samples *= target_peak / np.max(np.abs(output_samples))
    wavfile.write(
        OUTPUT_WAV_PATH,
        SAMPLE_RATE,
        output_samples.astype(np.float32),
    )
    print(f"saved: {OUTPUT_WAV_PATH}")

    # 保存後の32-bit FLOAT WAVを読み戻し、実ファイルを最終表示へ反映する。
    output_sample_rate, output_samples = wavfile.read(OUTPUT_WAV_PATH)
    output_times, output_frequencies, output_magnitude_db = (
        calculate_magnitude_spectrogram(output_samples, output_sample_rate)
    )
    fig = create_spectrogram_figure(
        output_times,
        output_frequencies,
        output_magnitude_db,
        "Relative magnitude [dB]",
        MIN_DISPLAY_DB,
        0.0,
        image_height_to_width_ratio,
    )
    save_and_show(fig, "04_output_magnitude_spectrogram.png")

    # 5. WAVへ保存した時間波形を表示する。
    sample_times = np.arange(output_samples.size) / output_sample_rate
    fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    axis.plot(sample_times, output_samples, color="black", linewidth=0.6)
    axis.set(
        xlabel="Time [s]",
        ylabel="Amplitude",
        xlim=(0.0, DURATION),
    )
    save_and_show(fig, "05_output_waveform.png")


if __name__ == "__main__":
    main()
