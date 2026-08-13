"""指定したWAVファイルの振幅スペクトログラムを表示する。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile


# 入力: 解析するWAVファイルを指定する。
BASE_DIR = Path(__file__).resolve().parent
INPUT_WAV_PATH = BASE_DIR / "process_00/art.wav"

# STFT: 時間・周波数binの分解能を決める。
FRAME_SIZE = 2048
OVERLAP_PERCENT = 90
HOP_SIZE = round(FRAME_SIZE * (1.0 - OVERLAP_PERCENT / 100.0))

# 描画: 相対dBの表示範囲、配色、カラーバーの寸法を決める。
MIN_DISPLAY_DB = -20.0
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


def magnitude_to_db(magnitude):
    """最大振幅を0 dBとして、表示用のdB行列へ変換する。"""

    reference = magnitude.max()
    minimum_magnitude = reference * 10.0 ** (MIN_DISPLAY_DB / 20.0)
    clipped_magnitude = np.maximum(magnitude, minimum_magnitude)
    return 20.0 * np.log10(clipped_magnitude / reference)


def create_stft(sample_rate):
    """振幅スペクトログラム計算用のShortTimeFFTを作る。"""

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


def create_spectrogram_figure(
    times,
    frequencies,
    values,
    duration,
    sample_rate,
):
    """時間と周波数を軸にした振幅スペクトログラムを描画する。"""

    fig, axis = plt.subplots(constrained_layout=True)
    plotted_image = axis.pcolormesh(
        times,
        frequencies,
        values,
        shading="auto",
        cmap=SPECTROGRAM_CMAP,
        vmin=MIN_DISPLAY_DB,
        vmax=0.0,
    )
    axis.set(
        xlabel="Time [s]",
        ylabel="Frequency [Hz]",
        xlim=(0.0, duration),
        ylim=(0.0, sample_rate / 2.0),
    )
    add_height_matched_colorbar(
        fig,
        axis,
        plotted_image,
        "Relative magnitude [dB]",
    )
    return fig


def main():
    sample_rate, samples = wavfile.read(INPUT_WAV_PATH)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)

    times, frequencies, magnitude_db = calculate_magnitude_spectrogram(
        samples,
        sample_rate,
    )
    duration = samples.size / sample_rate

    fig = create_spectrogram_figure(
        times,
        frequencies,
        magnitude_db,
        duration,
        sample_rate,
    )
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
