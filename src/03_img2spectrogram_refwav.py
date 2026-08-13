from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import signal
from scipy.io import wavfile


# 入出力先: 元音声、入力画像、工程図、生成するWAVの保存先を指定する。
BASE_DIR = Path(__file__).resolve().parent
SOURCE_WAV_PATH = BASE_DIR / "audio" / "uguisu.wav"
IMAGE_PATH = BASE_DIR / "image" / "cat.png"
PROCESS_DIR = BASE_DIR / "process_03"
OUTPUT_WAV_PATH = PROCESS_DIR / "art.wav"

# STFT: 時間・周波数binの分解能を決める。
FRAME_SIZE = 2048
OVERLAP_PERCENT = 90
HOP_SIZE = round(FRAME_SIZE * (1.0 - OVERLAP_PERCENT / 100.0))

# 画像配置: 画像を埋め込む時間・周波数範囲と振幅の減衰量を決める。
ART_TIME_RANGE = (0.5, 2.0)
ART_FREQUENCY_RANGE = (8000.0, 20000.0)
IMAGE_ATTENUATION_DB = 6.0

# 画像処理: ポスター化とBlur+Sobel輪郭を独立して有効化する。
ENABLE_POSTERIZATION = True
ENABLE_BLUR_SOBEL = True

# ポスター化: 階調数と、Sobel合成時の背景面の減衰量を決める。
POSTER_LEVELS = 4
POSTER_ATTENUATION_DB = 12.0

# Sobel輪郭検出: 平滑化、勾配、正規化、閾値処理の条件を決める。
GAUSSIAN_KERNEL_SIZE = 5
SOBEL_KERNEL_SIZE = 3
SOBEL_NORMALIZATION_PERCENTILE = 99.0
SOBEL_THRESHOLD = 0.10

# 位相推定・音量: Griffin–Lim法の反復回数と出力ピークを決める。
GRIFFIN_LIM_ITERATIONS = 10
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


def pcm_to_float(samples):
    """WAVのPCM値をfloat64の振幅へ変換する。"""

    if np.issubdtype(samples.dtype, np.floating):
        converted = samples.astype(np.float64)
    elif np.issubdtype(samples.dtype, np.signedinteger):
        dtype_info = np.iinfo(samples.dtype)
        scale = float(max(abs(dtype_info.min), dtype_info.max))
        converted = samples.astype(np.float64) / scale
    elif np.issubdtype(samples.dtype, np.unsignedinteger):
        dtype_info = np.iinfo(samples.dtype)
        midpoint = (dtype_info.max + 1.0) / 2.0
        converted = (samples.astype(np.float64) - midpoint) / midpoint
    else:
        raise ValueError(f"Unsupported WAV sample dtype: {samples.dtype}")

    if not np.isfinite(converted).all():
        raise ValueError("The source WAV contains non-finite samples.")
    return converted


def load_wav_mono(path):
    """WAVをfloat64で読み込み、ステレオの場合はモノラル化する。"""

    sample_rate, samples = wavfile.read(path)
    if samples.ndim not in (1, 2):
        raise ValueError(f"Unsupported WAV shape: {samples.shape}")

    samples = pcm_to_float(samples)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if samples.size == 0:
        raise ValueError("The source WAV is empty.")
    if np.max(np.abs(samples)) == 0.0:
        raise ValueError("The source WAV is silent.")
    return sample_rate, samples


def normalize_magnitude(magnitude, name):
    """振幅行列の最大値を1へ正規化する。"""

    peak = magnitude.max()
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError(f"{name} has no positive magnitude.")
    return magnitude / peak


def process_image(image, enable_posterization, enable_blur_sobel):
    """設定した画像処理を適用し、0〜1の振幅行列を作る。"""

    rgba = np.array(image.convert("RGBA"), dtype=np.uint8)
    grayscale = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY)
    alpha = rgba[..., 3].astype(np.float64) / 255.0
    inverted_brightness = 1.0 - grayscale.astype(np.float64) / 255.0

    original_magnitude = normalize_magnitude(
        inverted_brightness * alpha,
        "Original image",
    )
    background_magnitude = original_magnitude

    if enable_posterization:
        if POSTER_LEVELS < 2:
            raise ValueError("POSTER_LEVELS must be at least 2.")
        posterized_magnitude = np.round(
            inverted_brightness * (POSTER_LEVELS - 1)
        ) / (POSTER_LEVELS - 1)
        posterized_magnitude *= alpha
        background_magnitude = normalize_magnitude(
            posterized_magnitude,
            "Posterized image",
        )

    if not enable_blur_sobel:
        return normalize_magnitude(background_magnitude, "Processed image")

    if GAUSSIAN_KERNEL_SIZE <= 0 or GAUSSIAN_KERNEL_SIZE % 2 == 0:
        raise ValueError("GAUSSIAN_KERNEL_SIZE must be a positive odd number.")
    if SOBEL_KERNEL_SIZE not in (1, 3, 5, 7):
        raise ValueError("SOBEL_KERNEL_SIZE must be 1, 3, 5, or 7.")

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

    nonzero_edges = sobel_magnitude[sobel_magnitude > 0.0]
    if nonzero_edges.size:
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
        sobel_magnitude = normalize_magnitude(sobel_magnitude, "Sobel image")
    else:
        sobel_magnitude = np.zeros_like(background_magnitude)

    background_gain = 10.0 ** (-POSTER_ATTENUATION_DB / 20.0)
    processed_magnitude = np.maximum(
        sobel_magnitude,
        background_magnitude * background_gain,
    )
    return normalize_magnitude(processed_magnitude, "Processed image")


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


def validate_configuration(duration, nyquist, time_range, frequency_range):
    """画像配置と反復計算の設定値を検証する。"""

    time_start, time_end = time_range
    frequency_start, frequency_end = frequency_range
    if not 0.0 <= time_start < time_end <= duration:
        raise ValueError(
            f"ART_TIME_RANGE must be within 0.0–{duration:.6f} seconds."
        )
    if not 0.0 <= frequency_start < frequency_end <= nyquist:
        raise ValueError(
            f"ART_FREQUENCY_RANGE must be within 0.0–{nyquist:.1f} Hz."
        )
    if IMAGE_ATTENUATION_DB < 0.0:
        raise ValueError("IMAGE_ATTENUATION_DB must be non-negative.")
    if GRIFFIN_LIM_ITERATIONS < 1:
        raise ValueError("GRIFFIN_LIM_ITERATIONS must be at least 1.")


def create_image_magnitude(
    processed_magnitude,
    source_magnitude,
    times,
    frequencies,
    time_range,
    frequency_range,
    attenuation_db,
):
    """加工画像を指定範囲へ配置し、元音声基準の振幅へ調整する。"""

    time_indices = np.flatnonzero(
        (times >= time_range[0]) & (times <= time_range[1])
    )
    frequency_indices = np.flatnonzero(
        (frequencies >= frequency_range[0])
        & (frequencies <= frequency_range[1])
    )
    if time_indices.size == 0 or frequency_indices.size == 0:
        raise ValueError("The selected image range contains no STFT bins.")

    frequency_oriented_image = np.flipud(processed_magnitude)
    resized_magnitude = np.array(
        Image.fromarray(frequency_oriented_image.astype(np.float32)).resize(
            (time_indices.size, frequency_indices.size),
            Image.Resampling.BILINEAR,
        ),
        dtype=np.float64,
    )
    resized_magnitude = normalize_magnitude(resized_magnitude, "Resized image")

    source_peak = source_magnitude.max()
    if not np.isfinite(source_peak) or source_peak <= 0.0:
        raise ValueError("The source spectrogram has no positive magnitude.")
    image_peak = source_peak * 10.0 ** (-attenuation_db / 20.0)
    resized_magnitude *= image_peak

    image_magnitude = np.zeros_like(source_magnitude)
    image_magnitude[np.ix_(frequency_indices, time_indices)] = resized_magnitude
    return image_magnitude, time_indices, frequency_indices


def magnitude_to_db(magnitude, reference):
    """指定した振幅を0 dB基準として、表示用のdB行列へ変換する。"""

    if not np.isfinite(reference) or reference <= 0.0:
        raise ValueError("The dB reference must be positive.")
    minimum_magnitude = reference * 10.0 ** (MIN_DISPLAY_DB / 20.0)
    clipped_magnitude = np.maximum(magnitude, minimum_magnitude)
    return 20.0 * np.log10(clipped_magnitude / reference)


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
    duration,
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
        xlim=(0.0, duration),
        ylim=(0.0, frequencies[-1]),
    )
    axis.set_box_aspect(image_height_to_width_ratio)
    add_height_matched_colorbar(fig, axis, plotted_image, colorbar_label)
    return fig


def main():
    PROCESS_DIR.mkdir(parents=True, exist_ok=True)

    sample_rate, source_samples = load_wav_mono(SOURCE_WAV_PATH)
    sample_count = source_samples.size
    duration = sample_count / sample_rate
    validate_configuration(
        duration,
        sample_rate / 2.0,
        ART_TIME_RANGE,
        ART_FREQUENCY_RANGE,
    )

    with Image.open(IMAGE_PATH) as image:
        processed_magnitude = process_image(
            image,
            ENABLE_POSTERIZATION,
            ENABLE_BLUR_SOBEL,
        )
    image_height_to_width_ratio = (
        processed_magnitude.shape[0] / processed_magnitude.shape[1]
    )

    fig = create_image_figure(processed_magnitude, "Normalized magnitude")
    save_and_show(fig, "01_image_magnitude.png")

    stft = create_stft(sample_rate)
    source_spectrogram = stft.stft(source_samples)
    source_magnitude = np.abs(source_spectrogram)
    source_phase = np.angle(source_spectrogram)
    source_peak = source_magnitude.max()
    times = stft.t(sample_count)
    frequencies = stft.f

    image_magnitude, time_indices, frequency_indices = create_image_magnitude(
        processed_magnitude,
        source_magnitude,
        times,
        frequencies,
        ART_TIME_RANGE,
        ART_FREQUENCY_RANGE,
        IMAGE_ATTENUATION_DB,
    )
    target_magnitude = np.maximum(source_magnitude, image_magnitude)
    image_dominant = image_magnitude > source_magnitude

    source_magnitude_db = magnitude_to_db(source_magnitude, source_peak)
    image_magnitude_db = magnitude_to_db(image_magnitude, source_peak)
    target_magnitude_db = magnitude_to_db(target_magnitude, source_peak)

    fig = create_spectrogram_figure(
        times,
        frequencies,
        source_magnitude_db,
        duration,
        "Relative magnitude [dB]",
        MIN_DISPLAY_DB,
        0.0,
        image_height_to_width_ratio,
    )
    save_and_show(fig, "02_source_magnitude_spectrogram.png")

    fig = create_spectrogram_figure(
        times,
        frequencies,
        image_magnitude_db,
        duration,
        "Relative magnitude [dB]",
        MIN_DISPLAY_DB,
        0.0,
        image_height_to_width_ratio,
    )
    save_and_show(fig, "03_image_magnitude_spectrogram.png")

    fig = create_spectrogram_figure(
        times,
        frequencies,
        target_magnitude_db,
        duration,
        "Relative magnitude [dB]",
        MIN_DISPLAY_DB,
        0.0,
        image_height_to_width_ratio,
    )
    save_and_show(fig, "04_target_magnitude_spectrogram.png")

    fig = create_spectrogram_figure(
        times,
        frequencies,
        source_phase,
        duration,
        "Phase [rad]",
        -np.pi,
        np.pi,
        image_height_to_width_ratio,
    )
    save_and_show(fig, "05_source_phase_spectrogram.png")

    print(f"source sample rate: {sample_rate} Hz")
    print(f"source duration: {duration:.6f} s")
    print(f"STFT shape: {source_spectrogram.shape}")
    print(
        "image range shape: "
        f"({frequency_indices.size}, {time_indices.size})"
    )
    print(f"source magnitude peak: {source_peak:.9f}")
    print(f"image attenuation: {IMAGE_ATTENUATION_DB:.1f} dB")
    print(f"image magnitude peak: {image_magnitude.max():.9f}")
    print(f"image-dominant bins: {np.count_nonzero(image_dominant)}")

    # 元音声の位相を初期値にし、ターゲット振幅を固定して位相を更新する。
    phase = source_phase.copy()
    for iteration in range(1, GRIFFIN_LIM_ITERATIONS + 1):
        target_spectrogram = target_magnitude * np.exp(1j * phase)
        output_samples = stft.istft(target_spectrogram, k1=sample_count)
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

    output_peak = np.max(np.abs(output_samples))
    if not np.isfinite(output_peak) or output_peak <= 0.0:
        raise ValueError("Griffin–Lim produced an invalid output waveform.")
    target_peak = 10.0 ** (FINAL_PEAK_DBFS / 20.0)
    output_samples *= target_peak / output_peak
    wavfile.write(
        OUTPUT_WAV_PATH,
        sample_rate,
        output_samples.astype(np.float32),
    )
    print(f"saved: {OUTPUT_WAV_PATH}")

    output_sample_rate, saved_samples = load_wav_mono(OUTPUT_WAV_PATH)
    output_stft = create_stft(output_sample_rate)
    output_spectrogram = output_stft.stft(saved_samples)
    output_magnitude = np.abs(output_spectrogram)
    output_times = output_stft.t(saved_samples.size)
    output_frequencies = output_stft.f
    output_duration = saved_samples.size / output_sample_rate
    output_magnitude_db = magnitude_to_db(
        output_magnitude,
        output_magnitude.max(),
    )

    fig = create_spectrogram_figure(
        output_times,
        output_frequencies,
        output_magnitude_db,
        output_duration,
        "Relative magnitude [dB]",
        MIN_DISPLAY_DB,
        0.0,
        image_height_to_width_ratio,
    )
    save_and_show(fig, "06_output_magnitude_spectrogram.png")

    sample_times = np.arange(saved_samples.size) / output_sample_rate
    fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    axis.plot(sample_times, saved_samples, color="black", linewidth=0.6)
    axis.set(
        xlabel="Time [s]",
        ylabel="Amplitude",
        xlim=(0.0, output_duration),
    )
    save_and_show(fig, "07_output_waveform.png")


if __name__ == "__main__":
    main()