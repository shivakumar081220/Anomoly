import argparse
import logging
import sys
from os import path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QIcon, QPalette
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
from PyQt5.QtMultimediaWidgets import QVideoWidget
from PyQt5.QtWidgets import QApplication, QWidget, QPushButton, QHBoxLayout, QVBoxLayout, QLabel, \
    QSlider, QStyle, QSizePolicy, QFileDialog, QProgressBar
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from backend.inference import iter_video_clips, validate_video
from feature_extractor import to_segments
from network.TorchUtils import TorchModel
from network.c3d import C3D
from utils.utils import build_transforms


def get_args():
    parser = argparse.ArgumentParser(description="Video Demo For Anomaly Detection")

    parser.add_argument('--feature_extractor',
                        default='c3d.pickle',
                        help='path to the 3d model for feature extraction')
    parser.add_argument('--feature_method',
                        default='c3d',
                        choices=['c3d'],
                        help='method to use for feature extraction')
    parser.add_argument('--ad_model',
                        default=path.join("exps", "models", "epoch_20000.pt"),
                        help="path to the trained AD model")
    parser.add_argument('--n_segments',
                        type=int,
                        default=32,
                        help='number of segments to use for features averaging')

    return parser.parse_args()


def load_models(feature_extractor_path, ad_model_path, features_method='c3d', device=None):
    """
    Loads both feature extractor and anomaly detector from the given paths
    :param feature_extractor_path: path of the features extractor weights to load
    :param ad_model_path: path of the anomaly detector weights to load
    :param features_method: name of the model to use for features extraction
    :param device: device to use for the models
    :return: anomaly_detector, feature_extractor
    """
    if not path.isfile(feature_extractor_path):
        raise FileNotFoundError(f"Feature extractor weights not found: {feature_extractor_path}")
    if not path.isfile(ad_model_path):
        raise FileNotFoundError(f"Anomaly detector checkpoint not found: {ad_model_path}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_extractor, anomaly_detector = None, None

    if features_method == 'c3d':
        logging.info(f"Loading feature extractor from {feature_extractor_path}")
        feature_extractor = C3D(pretrained=feature_extractor_path)

    else:
        raise NotImplementedError(f"Features extraction method {features_method} not implemented")

    feature_extractor = feature_extractor.to(device).eval()

    logging.info(f"Loading anomaly detector from {ad_model_path}")
    anomaly_detector = TorchModel.load_model(model_path=ad_model_path)[1].to(device).eval()

    return anomaly_detector, feature_extractor


def figure2opencv(figure):
    figure.canvas.draw()
    img = np.fromstring(figure.canvas.tostring_rgb(), dtype=np.uint8, sep='')
    img = img.reshape(figure.canvas.get_width_height()[::-1] + (3,))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def features_extraction(video_path, model, device, batch_size=1, frame_stride=1, clip_length=16, n_segments=32, bar=None, feature_method='c3d'):
    """
    Extracts features of the video. The returned features will be returned after averaging over the required number of
    video segments.
    :param video_path: path of the video to predict
    :param model: model to use for feature extraction
    :param device: device to use for loading data
    :param batch_size: batch size to use for loading data
    :param frame_stride: interval between frames to load
    :param clip_length: number of frames to use for loading each video sample
    :param n_segments: how many chunks the video should be divided into
    :return: features list (n_segments, feature_dim), usually (32, 4096) as in the original paper
    """
    if batch_size <= 0 or n_segments <= 0:
        raise ValueError("Batch size and segment count must be positive")
    metadata = validate_video(video_path)
    clips_per_video = (metadata["frame_count"] + clip_length * frame_stride - 1) // (clip_length * frame_stride)
    if bar is not None:
        bar.setRange(0, clips_per_video)

    transform = build_transforms(mode=feature_method)
    pending_clips = []
    feature_batches = []
    clip_count = 0

    with torch.no_grad():
        for clip in iter_video_clips(video_path, clip_length, frame_stride):
            pending_clips.append(transform(torch.from_numpy(clip)))
            if len(pending_clips) == batch_size:
                outputs = model(torch.stack(pending_clips).to(device))
                if outputs.ndim != 2 or outputs.shape[1] != 4096:
                    raise ValueError("C3D must return 4,096-dimensional clip features")
                feature_batches.append(outputs.detach().cpu().numpy())
                pending_clips = []
                clip_count += batch_size
                if bar is not None:
                    bar.setValue(clip_count)

        if pending_clips:
            outputs = model(torch.stack(pending_clips).to(device))
            if outputs.ndim != 2 or outputs.shape[1] != 4096:
                raise ValueError("C3D must return 4,096-dimensional clip features")
            feature_batches.append(outputs.detach().cpu().numpy())
            clip_count += len(pending_clips)
            if bar is not None:
                bar.setValue(clip_count)

    if not feature_batches:
        raise ValueError("No decodable video frames were found")
    return to_segments(np.concatenate(feature_batches, axis=0), n_segments)


def ad_prediction(model, features, device=None):
    """
    Creates frediction for the given feature vectors
    :param model: model to use for anomaly detection
    :param features: features of the video clips
    :param device: device to use for loading the features
    :return: anomaly predictions for the video segments
    """
    logging.info(f"Performing anomaly detection...")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = torch.as_tensor(features, dtype=torch.float32, device=device)
    with torch.no_grad():
        preds = model(features)

    return preds.detach().cpu().numpy().flatten()


class Window(QWidget):
    """
    Anomaly detection gui
    Based on media player code from: https://codeloop.org/python-how-to-create-media-player-in-pyqt5/
    """

    def __init__(self):
        super().__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.setWindowTitle("Anomaly Media Player")
        self.setGeometry(350, 100, 1500, 700)
        self.setWindowIcon(QIcon('player.png'))

        p = self.palette()
        p.setColor(QPalette.Window, Qt.black)
        self.setPalette(p)

        self.init_ui()

        self.y_pred = None
        self.duration = None

        self.showMaximized()

    def init_ui(self):
        # create media player object
        self.mediaPlayer = QMediaPlayer(None, QMediaPlayer.VideoSurface)

        # create videowidget object
        videowidget = QVideoWidget()

        # create open button
        openBtn = QPushButton('Open Video')
        openBtn.clicked.connect(self.open_file)

        # create button for playing
        self.playBtn = QPushButton()
        self.playBtn.setEnabled(False)
        self.playBtn.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.playBtn.clicked.connect(self.play_video)

        # create slider
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderMoved.connect(self.set_position)

        # create label
        self.label = QLabel()
        self.label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

        # create hbox layout
        hboxLayout = QHBoxLayout()
        hboxLayout.setContentsMargins(0, 0, 0, 0)

        # set widgets to the hbox layout
        hboxLayout.addWidget(openBtn)
        hboxLayout.addWidget(self.playBtn)
        hboxLayout.addWidget(self.slider)

        # AD signal
        self.figure = plt.figure()
        self.canvas = FigureCanvas(self.figure)

        # Feature extraction progress bar
        self.pbar = QProgressBar()
        self.pbar.setTextVisible(True)

        hboxLayout1 = QHBoxLayout()
        hboxLayout1.setContentsMargins(0, 0, 0, 0)
        hboxLayout1.addWidget(videowidget)
        hboxLayout1.addWidget(self.canvas)

        # create vbox layout
        vboxLayout = QVBoxLayout()
        vboxLayout.addLayout(hboxLayout1)
        vboxLayout.addLayout(hboxLayout)
        vboxLayout.addWidget(self.label)
        vboxLayout.addWidget(self.pbar)

        self.setLayout(vboxLayout)

        self.mediaPlayer.setVideoOutput(videowidget)

        # media player signals
        self.mediaPlayer.stateChanged.connect(self.mediastate_changed)

        self.mediaPlayer.positionChanged.connect(self.position_changed)
        self.mediaPlayer.positionChanged.connect(self.plot)

        self.mediaPlayer.durationChanged.connect(self.duration_changed)

    def open_file(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Open Video")
        print(filename)
        if filename != '':
            self.mediaPlayer.setMedia(QMediaContent(QUrl.fromLocalFile(filename)))
            self.playBtn.setEnabled(True)

            features = features_extraction(video_path=filename,
                                           model=feature_extractor,
                                           device=self.device,
                                           n_segments=args.n_segments,
                                           bar=self.pbar,
                                           feature_method=args.feature_method)

            self.y_pred = ad_prediction(model=anomaly_detector,
                                   features=features,
                                   device=self.device, )

    def play_video(self):
        if self.mediaPlayer.state() == QMediaPlayer.PlayingState:
            self.mediaPlayer.pause()
        else:
            self.mediaPlayer.play()

    def mediastate_changed(self, state):
        if self.mediaPlayer.state() == QMediaPlayer.PlayingState:
            self.playBtn.setIcon(
                self.style().standardIcon(QStyle.SP_MediaPause)
            )

        else:
            self.playBtn.setIcon(
                self.style().standardIcon(QStyle.SP_MediaPlay)

            )

    def position_changed(self, position):
        self.slider.setValue(position)

    def duration_changed(self, duration):
        self.slider.setRange(0, duration)
        self.duration = duration

        if self.y_pred is not None:
            self.y_pred = np.repeat(self.y_pred, duration // len(self.y_pred))

    def set_position(self, position):
        self.mediaPlayer.setPosition(position)

    def handle_errors(self):
        self.playBtn.setEnabled(False)
        self.label.setText("Error: " + self.mediaPlayer.errorString())

    def plot(self, position):
        if self.y_pred is not None:
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.set_xlim(0, self.mediaPlayer.duration())
            ax.set_ylim(-0.1, 1.1)
            if (position < len(self.y_pred)):
                ax.set_title("Anomaly Score: " + str(self.y_pred[position]))
            ax.plot(self.y_pred[:position], '*-')
            self.canvas.draw()


if __name__ == '__main__':
    args = get_args()

    anomaly_detector, feature_extractor = load_models(args.feature_extractor,
                                                      args.ad_model,
                                                      features_method=args.feature_method,
                                                      device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), )

    app = QApplication(sys.argv)
    window = Window()
    sys.exit(app.exec_())
